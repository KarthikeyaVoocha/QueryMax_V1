"""
LAYER 2: SQL Query Cache (Embeddings-Based)
============================================

Purpose: Cache GENERATED SQL queries, not results.
Data changes frequently, but query patterns repeat.

Example:
- "show me users in hyd" → Cache SQL: SELECT * FROM users WHERE city = 'Hyderabad'
- "show users from hyderabad" → Cache hit, reuse SQL
- Execute SQL fresh every time (data might have changed)

Benefit: Skip LLM call (expensive, slow), go straight to execution
"""

import json
import hashlib
import time
from typing import Optional, Dict, Any
from datetime import datetime
import numpy as np
from sentence_transformers import SentenceTransformer
import redis
from loguru import logger

from config import (
    EMBEDDING_MODEL,
    SEMANTIC_CACHE_THRESHOLD,
    CACHE_TTL_HOURS,
    REDIS_HOST,
    REDIS_PORT,
    REDIS_DB
)


class SQLCache:
    """
    Cache for SQL queries using semantic embeddings.
    
    Stores: Query text → Generated SQL
    Does NOT store: Query results (data changes)
    """
    
    def __init__(self):
        """Initialize SQL cache"""
        
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        
        # Connect to Redis
        self.redis_client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=REDIS_DB,
            decode_responses=False
        )
        
        try:
            self.redis_client.ping()
            logger.info("SQLCache connected to Redis")
        except Exception as e:
            logger.error(f"Failed to connect to Redis: {e}")
            raise
        
        self.threshold = SEMANTIC_CACHE_THRESHOLD
        self.ttl_seconds = CACHE_TTL_HOURS * 3600
    
    def get_embedding(self, text: str) -> np.ndarray:
        """Convert text to embedding vector"""
        text = text.lower().strip()
        embedding = self.embedding_model.encode(text, convert_to_numpy=True)
        return embedding
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity"""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
    
    async def get_cached_sql(
        self,
        query: str,
        tenant_id: str
    ) -> Optional[Dict[str, Any]]:
        """
        Check if similar query exists in cache.
        
        Args:
            query: Natural language query
            tenant_id: Tenant ID
            
        Returns:
            Dict with cached SQL if found, None otherwise
            {
                "sql": "SELECT ...",
                "original_query": "show users in hyd",
                "similarity": 0.95,
                "cached_at": "2024-01-01T00:00:00"
            }
        """
        start_time = time.time()
        
        # Generate embedding for query
        query_embedding = self.get_embedding(query)
        
        # Search cache
        cache_key_pattern = f"sql_cache:{tenant_id}:*"
        
        best_match = None
        best_similarity = 0.0
        
        for key in self.redis_client.scan_iter(match=cache_key_pattern, count=100):
            try:
                cached_data = self.redis_client.hgetall(key)
                
                if not cached_data:
                    continue
                
                # Get cached embedding
                cached_embedding = np.frombuffer(
                    cached_data[b'embedding'],
                    dtype=np.float32
                )
                
                # Calculate similarity
                similarity = self.cosine_similarity(query_embedding, cached_embedding)
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match = {
                        'sql': cached_data[b'sql'].decode('utf-8'),
                        'original_query': cached_data[b'query'].decode('utf-8'),
                        'similarity': similarity,
                        'cached_at': cached_data[b'cached_at'].decode('utf-8'),
                        'hit_count': int(cached_data.get(b'hit_count', 0))
                    }
                    
                    # Increment hit count
                    self.redis_client.hincrby(key, 'hit_count', 1)
                
            except Exception as e:
                logger.warning(f"Error reading cache: {e}")
                continue
        
        # Check threshold
        if best_match and best_similarity >= self.threshold:
            logger.info(
                "SQL Cache HIT",
                query=query[:50],
                matched_query=best_match['original_query'][:50],
                similarity=f"{best_similarity:.3f}",
                hit_count=best_match['hit_count'],
                latency_ms=int((time.time() - start_time) * 1000)
            )
            return best_match
        
        logger.info(
            "SQL Cache MISS",
            query=query[:50],
            best_similarity=f"{best_similarity:.3f}" if best_match else "N/A",
            latency_ms=int((time.time() - start_time) * 1000)
        )
        return None
    
    async def cache_sql(
        self,
        query: str,
        sql: str,
        tenant_id: str
    ) -> bool:
        """
        Store generated SQL in cache.
        
        Args:
            query: Original natural language query
            sql: Generated SQL
            tenant_id: Tenant ID
            
        Returns:
            True if cached successfully
        """
        try:
            # Generate embedding
            query_embedding = self.get_embedding(query)
            
            # Create cache key
            query_hash = hashlib.sha256(query.encode()).hexdigest()[:16]
            cache_key = f"sql_cache:{tenant_id}:{query_hash}"
            
            # Store in Redis
            cache_data = {
                'query': query.encode('utf-8'),
                'sql': sql.encode('utf-8'),
                'embedding': query_embedding.astype(np.float32).tobytes(),
                'cached_at': datetime.utcnow().isoformat().encode('utf-8'),
                'tenant_id': tenant_id.encode('utf-8'),
                'hit_count': 0
            }
            
            self.redis_client.hset(cache_key, mapping=cache_data)
            self.redis_client.expire(cache_key, self.ttl_seconds)
            
            logger.info(
                "Cached SQL",
                query=query[:50],
                sql=sql[:100],
                ttl_hours=CACHE_TTL_HOURS
            )
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to cache SQL: {e}")
            return False
    
    def get_cache_stats(self, tenant_id: str) -> Dict[str, Any]:
        """Get cache statistics"""
        pattern = f"sql_cache:{tenant_id}:*"
        
        total_entries = 0
        total_hits = 0
        
        for key in self.redis_client.scan_iter(match=pattern, count=100):
            total_entries += 1
            cached_data = self.redis_client.hgetall(key)
            total_hits += int(cached_data.get(b'hit_count', 0))
        
        return {
            "tenant_id": tenant_id,
            "total_cached_queries": total_entries,
            "total_cache_hits": total_hits,
            "avg_hits_per_query": round(total_hits / total_entries, 2) if total_entries > 0 else 0,
            "ttl_hours": CACHE_TTL_HOURS,
            "threshold": self.threshold
        }
    
    def clear_cache(self, tenant_id: Optional[str] = None):
        """Clear SQL cache"""
        pattern = f"sql_cache:{tenant_id}:*" if tenant_id else "sql_cache:*"
        
        count = 0
        for key in self.redis_client.scan_iter(match=pattern, count=100):
            self.redis_client.delete(key)
            count += 1
        
        logger.info(f"Cleared {count} SQL cache entries", tenant_id=tenant_id)


# ==================== USAGE EXAMPLE ====================

if __name__ == "__main__":
    """Test SQL cache"""
    import asyncio
    
    async def test_sql_cache():
        cache = SQLCache()
        
        tenant_id = "tenant_1"
        
        # Original query
        query1 = "show me users in hyderabad"
        sql1 = "SELECT * FROM users WHERE city = 'Hyderabad' AND tenant_id = 'tenant_1' LIMIT 100"
        
        # Cache it
        print("Caching SQL query...")
        await cache.cache_sql(query1, sql1, tenant_id)
        
        # Test similar queries
        similar_queries = [
            "show users from hyd",
            "get users in hyderabad",
            "list all users in hyderbad",  # Spelling mistake
            "show me all users from Hyderabad",
        ]
        
        print("\n" + "="*60)
        print("TESTING SQL CACHE (Similar Queries)")
        print("="*60)
        
        for query in similar_queries:
            print(f"\nQuery: {query}")
            
            cached = await cache.get_cached_sql(query, tenant_id)
            
            if cached:
                print(f"✓ CACHE HIT (similarity: {cached['similarity']:.3f})")
                print(f"  Original: {cached['original_query']}")
                print(f"  SQL: {cached['sql'][:80]}...")
                print(f"  Hit count: {cached['hit_count']}")
            else:
                print("✗ CACHE MISS - Need to call LLM")
        
        # Different query (should miss)
        print(f"\n{'='*60}")
        print("Testing different query (should MISS):")
        different_query = "show me orders from last week"
        print(f"Query: {different_query}")
        
        cached = await cache.get_cached_sql(different_query, tenant_id)
        print("✗ CACHE MISS" if not cached else f"✓ CACHE HIT")
        
        # Stats
        print(f"\n{'='*60}")
        print("CACHE STATISTICS:")
        print("="*60)
        stats = cache.get_cache_stats(tenant_id)
        print(json.dumps(stats, indent=2))
    
    asyncio.run(test_sql_cache())