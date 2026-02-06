"""
LAYER 3: Schema RAG (Retrieval-Augmented Generation)
======================================================

Responsibilities:
1. Check if schema exists in RAG
2. If not, extract schema from database
3. Store schema in vector store (for semantic search)
4. Retrieve relevant schema for query

Schema is stored with embeddings for semantic matching.
Example: "show users in hyd" → retrieves "users" table schema
"""

import json
import hashlib
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
from decimal import Decimal
import asyncpg
import numpy as np
from sentence_transformers import SentenceTransformer
import redis
from loguru import logger

from config import (
    DATABASE_CREDENTIALS,
    EMBEDDING_MODEL,
    REDIS_HOST,
    REDIS_PORT,
    REDIS_DB,
    SCHEMA_REFRESH_HOURS,
    AUTO_EXTRACT_SCHEMA
)


# FIX: JSON Serialization Handler for database objects
def json_serializer(obj):
    """
    JSON serializer for objects not natively serializable (like Decimal or datetime).
    Converts Decimal, datetime, and timedelta objects to strings.
    """
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, (datetime, timedelta)):
        return obj.isoformat()
    # Let the default encoder handle other types
    raise TypeError(f'Object of type {type(obj).__name__} is not JSON serializable')


class SchemaRAG:
    """
    Schema storage and retrieval using RAG.
    
    Features:
    - Automatic schema extraction from database
    - Semantic search for relevant tables/columns
    - Schema caching (refresh periodically)
    - Multi-tenant schema isolation
    """
    
    def __init__(self):
        """Initialize Schema RAG"""
        
        # Load embedding model
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        
        # FIX: Use two clients - one for JSON and one for Binary data
        
        # 1. Client for JSON schema (decode_responses=True)
        self.redis_client_json = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=REDIS_DB,
            decode_responses=True  # Correct for reading JSON
        )

        # 2. Client for Binary embeddings (decode_responses=False)
        self.redis_client_binary = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=REDIS_DB,
            decode_responses=False # CRITICAL FIX: Do not decode binary embeddings
        )
        
        # Test connection
        try:
            self.redis_client_json.ping()
            logger.info("SchemaRAG connected to Redis")
        except Exception as e:
            logger.error(f"Failed to connect to Redis: {e}")
            raise
        
        self.schema_ttl_seconds = SCHEMA_REFRESH_HOURS * 3600
    
    async def get_schema(self, tenant_id: str) -> Dict[str, Any]:
        """
        Get schema for tenant.
        """
        schema_key = f"schema:{tenant_id}"
        
        # Check if schema exists in Redis (using JSON client)
        cached_schema = self.redis_client_json.get(schema_key)
        
        if cached_schema:
            logger.info(f"Schema found in RAG", tenant_id=tenant_id)
            return json.loads(cached_schema)
        
        # Schema not in RAG → extract from database
        logger.info(f"Schema not in RAG, extracting from database", tenant_id=tenant_id)
        
        if not AUTO_EXTRACT_SCHEMA:
            raise ValueError(f"Schema not found for tenant {tenant_id} and auto-extraction disabled")
        
        schema = await self.extract_schema_from_db(tenant_id)
        
        # Store in RAG
        await self.store_schema(tenant_id, schema)
        
        return schema
    
    async def extract_schema_from_db(self, tenant_id: str) -> Dict[str, Any]:
        """
        Extract schema from PostgreSQL database.
        """
        # Get database credentials
        db_config = DATABASE_CREDENTIALS.get(tenant_id)
        if not db_config:
            raise ValueError(f"No database credentials for tenant: {tenant_id}")
        
        logger.info(f"Extracting schema from database", tenant_id=tenant_id)
        
        # Connect to database
        conn = await asyncpg.connect(
            host=db_config['host'],
            port=db_config['port'],
            database=db_config['database'],
            user=db_config['user'],
            password=db_config['password']
        )
        
        try:
            schema = {
                "tenant_id": tenant_id,
                "extracted_at": datetime.utcnow().isoformat(),
                "tables": []
            }
            
            # Get all tables in public schema
            tables_query = """
                SELECT table_name 
                FROM information_schema.tables 
                WHERE table_schema = 'public'
                AND table_type = 'BASE TABLE'
                ORDER BY table_name
            """
            
            tables = await conn.fetch(tables_query)
            
            for table_row in tables:
                table_name = table_row['table_name']
                
                table_info = {
                    "name": table_name,
                    "columns": [],
                    "sample_values": {},
                    "row_count": 0
                }
                
                # Get columns for this table
                columns_query = """
                    SELECT 
                        column_name,
                        data_type,
                        is_nullable,
                        column_default
                    FROM information_schema.columns
                    WHERE table_schema = 'public'
                    AND table_name = $1
                    ORDER BY ordinal_position
                """
                
                columns = await conn.fetch(columns_query, table_name)
                
                for col in columns:
                    column_info = {
                        "name": col['column_name'],
                        "type": col['data_type'],
                        "nullable": col['is_nullable'] == 'YES',
                        "default": col['column_default']
                    }
                    
                    table_info["columns"].append(column_info)
                
                # Get sample values (first 3 rows)
                try:
                    sample_query = f'SELECT * FROM "{table_name}" LIMIT 3'
                    samples = await conn.fetch(sample_query)
                    
                    if samples:
                        # Convert to dict. Note: asyncpg may return Decimal or datetime
                        table_info["sample_values"] = [dict(row) for row in samples] 
                    
                    # Get row count
                    count_query = f'SELECT COUNT(*) as count FROM "{table_name}"'
                    count_result = await conn.fetchrow(count_query)
                    table_info["row_count"] = count_result['count']
                    
                except Exception as e:
                    logger.warning(f"Failed to get samples for table {table_name}: {e}")
                
                schema["tables"].append(table_info)
            
            logger.info(
                f"Schema extracted successfully",
                tenant_id=tenant_id,
                tables=len(schema["tables"])
            )
            
            return schema
            
        finally:
            await conn.close()
    
    async def store_schema(self, tenant_id: str, schema: Dict[str, Any]):
        """
        Store schema in Redis with embeddings.
        """
        schema_key = f"schema:{tenant_id}"
        
        # Store full schema (using JSON client with custom serializer)
        self.redis_client_json.setex(
            schema_key,
            self.schema_ttl_seconds,
            json.dumps(schema, default=json_serializer) # Use the custom serializer
        )
        
        # Store embeddings for each table (for semantic retrieval)
        for table in schema["tables"]:
            table_name = table["name"]
            
            # Create table description for embedding
            table_description = self._create_table_description(table)
            
            # Generate embedding
            embedding = self.embedding_model.encode(
                table_description,
                convert_to_numpy=True
            )
            
            # Store table embedding (using BINARY client)
            table_embedding_key = f"schema:{tenant_id}:table:{table_name}:embedding"
            
            self.redis_client_binary.setex(
                table_embedding_key,
                self.schema_ttl_seconds,
                embedding.astype(np.float32).tobytes() # Store as raw bytes
            )
            
            # Store table description (using JSON client)
            table_desc_key = f"schema:{tenant_id}:table:{table_name}:description"
            self.redis_client_json.setex(
                table_desc_key,
                self.schema_ttl_seconds,
                table_description
            )
        
        logger.info(
            f"Schema stored in RAG",
            tenant_id=tenant_id,
            tables=len(schema["tables"]),
            ttl_hours=SCHEMA_REFRESH_HOURS
        )
    
    def _create_table_description(self, table: Dict[str, Any]) -> str:
        """
        Create natural language description of table for embedding.
        """
        table_name = table["name"]
        columns = [col["name"] for col in table["columns"]]
        
        description = f"{table_name} table with columns {', '.join(columns)}"
        
        # Add sample values if available
        if table.get("sample_values"):
            # Use the custom serializer here to ensure sample values (which may contain
            # Decimal/datetime) are safely converted to string before embedding
            first_sample = table['sample_values'][0]
            serialized_sample = json.dumps(first_sample, default=json_serializer)
            description += f". Example data: {serialized_sample}"
        
        return description
    
    async def find_relevant_tables(
        self,
        query: str,
        tenant_id: str,
        top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Find most relevant tables for query using semantic search.
        """
        # Get query embedding
        query_embedding = self.embedding_model.encode(query, convert_to_numpy=True)
        
        # Get full schema
        schema = await self.get_schema(tenant_id)
        
        # Calculate similarity for each table
        table_scores = []
        
        for table in schema["tables"]:
            table_name = table["name"]
            
            # Get table embedding (using BINARY client)
            table_embedding_key = f"schema:{tenant_id}:table:{table_name}:embedding"
            table_embedding_bytes = self.redis_client_binary.get(table_embedding_key)
            
            if table_embedding_bytes is None:
                # If the key is missing (e.g., initial run or key expired), skip this table
                continue
            
            # Convert bytes back to numpy array (this is safe because we stored it as raw bytes)
            table_embedding = np.frombuffer(
                table_embedding_bytes,
                dtype=np.float32
            )
            
            # Calculate cosine similarity
            similarity = self._cosine_similarity(query_embedding, table_embedding)
            
            table_scores.append({
                "table": table,
                "similarity": similarity
            })
        
        # Sort by similarity
        table_scores.sort(key=lambda x: x["similarity"], reverse=True)
        
        # Return top K tables
        relevant_tables = table_scores[:top_k]
        
        logger.info(
            f"Found relevant tables",
            query=query[:50],
            tables=[t["table"]["name"] for t in relevant_tables],
            similarities=[f"{t['similarity']:.3f}" for t in relevant_tables]
        )
        
        return relevant_tables
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity"""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
    
    def get_filtered_schema(
        self,
        schema: Dict[str, Any],
        relevant_tables: List[str]
    ) -> Dict[str, Any]:
        """
        Filter schema to only include relevant tables.
        """
        filtered = {
            "tenant_id": schema["tenant_id"],
            "extracted_at": schema["extracted_at"],
            "tables": []
        }
        
        for table in schema["tables"]:
            if table["name"] in relevant_tables:
                filtered["tables"].append(table)
        
        return filtered


# ==================== USAGE EXAMPLE ====================

if __name__ == "__main__":
    """Test Schema RAG"""
    import asyncio
    
    async def test_schema_rag():
        rag = SchemaRAG()
        
        tenant_id = "tenant_1"
        
        print("="*60)
        print("SCHEMA RAG TEST")
        print("="*60)
        
        # Get schema (will extract if not in RAG)
        print("\n1. Getting schema...")
        schema = await rag.get_schema(tenant_id)
        
        print(f"\nExtracted {len(schema['tables'])} tables:")
        for table in schema['tables']:
            print(f"  - {table['name']} ({len(table['columns'])} columns, {table['row_count']} rows)")
        
        # Test semantic table search
        print("\n2. Testing semantic table search...")
        
        test_queries = [
            "show me users in hyderabad",
            "get all orders from last week",
            "list products with low stock"
        ]
        
        for query in test_queries:
            print(f"\nQuery: {query}")
            relevant = await rag.find_relevant_tables(query, tenant_id, top_k=2)
            
            for item in relevant:
                print(f"  ✓ {item['table']['name']} (similarity: {item['similarity']:.3f})")
    
    asyncio.run(test_schema_rag())