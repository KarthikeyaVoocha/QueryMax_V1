"""
Complete Query API Endpoint
Integrates all 6 security layers
"""

import time
from typing import Optional
from fastapi import APIRouter, HTTPException, Header
from pydantic import BaseModel, Field
from loguru import logger

# Import all layers
from layers.input_validation import InputValidator
from layers.schemantic_cache import SQLCache
from layers.schema_rag import SchemaRAG
from layers.constrained_llm_qwen import ConstrainedLLMGenerator
from layers.ast_verification import ASTSecurityVerifier
from layers.query_execution import SecureQueryExecutor, QueryLogger

# Initialize all layers (singleton pattern)
input_validator = InputValidator()
sql_cache = SQLCache()
schema_rag = SchemaRAG()
llm_generator = ConstrainedLLMGenerator()
ast_verifier = ASTSecurityVerifier()
query_executor = SecureQueryExecutor()

router = APIRouter()


# ==================== REQUEST/RESPONSE MODELS ====================

class QueryRequest(BaseModel):
    """Query request from client"""
    query: str = Field(
        ...,
        description="Natural language query",
        min_length=3,
        max_length=2000,
        example="show me users in hyderabad"
    )
    agent_id: Optional[str] = Field(
        default="default_agent",
        description="AI agent identifier"
    )


class QueryResponse(BaseModel):
    """Query response to client"""
    success: bool
    data: Optional[list] = None
    sql: Optional[str] = None
    error: Optional[str] = None
    metadata: dict = Field(default_factory=dict)


# ==================== API ENDPOINT ====================

@router.post("/query", response_model=QueryResponse)
async def execute_query(
    request: QueryRequest,
    x_tenant_id: str = Header(..., description="Tenant ID")
):
    """
    Execute natural language query against database.
    
    Complete flow with all 6 security layers:
    1. Input validation
    2. SQL cache check
    3. Schema RAG retrieval
    4. LLM generation (if cache miss)
    5. AST verification
    6. Secure execution
    
    Headers:
        X-Tenant-Id: Tenant identifier
    
    Body:
        query: Natural language query
        agent_id: AI agent identifier (optional)
    
    Returns:
        QueryResponse with data or error
    """
    
    start_time = time.time()
    tenant_id = x_tenant_id
    query = request.query
    agent_id = request.agent_id
    
    logger.info(
        "Query request received",
        tenant_id=tenant_id,
        agent_id=agent_id,
        query=query[:50]
    )
    
    try:
        # ==================== LAYER 1: INPUT VALIDATION ====================
        
        logger.info("Layer 1: Input validation")
        is_safe, error, sanitized_query = input_validator.validate_and_sanitize(query)
        
        if not is_safe:
            logger.warning(
                "Layer 1 BLOCKED",
                tenant_id=tenant_id,
                error=error
            )
            return QueryResponse(
                success=False,
                error=f"Invalid input: {error}",
                metadata={
                    "layer_blocked": "layer1_input_validation",
                    "total_time_ms": int((time.time() - start_time) * 1000)
                }
            )
        
        logger.info("Layer 1 PASSED")
        
        # ==================== LAYER 2: SQL CACHE CHECK ====================
        
        logger.info("Layer 2: SQL cache check")
        cached_sql = await sql_cache.get_cached_sql(sanitized_query, tenant_id)
        
        sql = None
        cached = False
        
        if cached_sql:
            # Cache hit - skip LLM
            sql = cached_sql['sql']
            cached = True
            
            logger.info(
                "Layer 2 CACHE HIT",
                similarity=cached_sql['similarity'],
                hit_count=cached_sql['hit_count']
            )
        else:
            # Cache miss - need to generate SQL
            logger.info("Layer 2 CACHE MISS - proceeding to LLM")
            
            # ==================== LAYER 3: SCHEMA RAG ====================
            
            logger.info("Layer 3: Schema RAG retrieval")
            
            # Get full schema
            full_schema = await schema_rag.get_schema(tenant_id)
            
            # Find relevant tables using semantic search
            relevant_tables = await schema_rag.find_relevant_tables(
                sanitized_query,
                tenant_id,
                top_k=3
            )
            
            # Filter schema to only relevant tables
            relevant_table_names = [t['table']['name'] for t in relevant_tables]
            filtered_schema = schema_rag.get_filtered_schema(
                full_schema,
                relevant_table_names
            )
            
            logger.info(
                "Layer 3 PASSED",
                relevant_tables=relevant_table_names
            )
            
            # ==================== LAYER 4: LLM GENERATION ====================
            
            logger.info("Layer 4: LLM generation (Qwen 3B)")
            
            try:
                # Generate structured SQL
                structured_output = llm_generator.generate(
                    user_query=sanitized_query,
                    schema=filtered_schema,
                    tenant_id=tenant_id
                )
                
                # Convert to SQL
                sql = llm_generator.to_sql(structured_output, tenant_id)
                
                logger.info(
                    "Layer 4 PASSED",
                    tables=structured_output.tables,
                    columns=len(structured_output.columns)
                )
                
                # Cache the generated SQL for future similar queries
                await sql_cache.cache_sql(sanitized_query, sql, tenant_id)
                
            except Exception as e:
                logger.error(f"Layer 4 FAILED: {e}")
                return QueryResponse(
                    success=False,
                    error="Failed to generate SQL query",
                    metadata={
                        "layer_blocked": "layer4_llm_generation",
                        "total_time_ms": int((time.time() - start_time) * 1000)
                    }
                )
        
        # ==================== LAYER 5: AST VERIFICATION ====================
        
        logger.info("Layer 5: AST verification")
        
        is_safe_sql, verification_error = ast_verifier.verify(sql, tenant_id)
        
        if not is_safe_sql:
            logger.warning(
                "Layer 5 BLOCKED",
                error=verification_error,
                sql=sql[:100]
            )
            return QueryResponse(
                success=False,
                error=f"SQL verification failed: {verification_error}",
                metadata={
                    "layer_blocked": "layer5_ast_verification",
                    "total_time_ms": int((time.time() - start_time) * 1000)
                }
            )
        
        logger.info("Layer 5 PASSED")
        
        # ==================== LAYER 6: SECURE EXECUTION ====================
        
        logger.info("Layer 6: Secure execution")
        
        execution_result = await query_executor.execute_query(
            sql=sql,
            tenant_id=tenant_id,
            query_context={
                "agent_id": agent_id,
                "original_query": query
            }
        )
        
        if not execution_result["success"]:
            logger.error(
                "Layer 6 FAILED",
                error=execution_result.get("error")
            )
            return QueryResponse(
                success=False,
                error=execution_result.get("error", "Query execution failed"),
                metadata={
                    "layer_blocked": "layer6_execution",
                    "total_time_ms": int((time.time() - start_time) * 1000)
                }
            )
        
        logger.info(
            "Layer 6 PASSED",
            rows=execution_result["row_count"],
            execution_time_ms=execution_result["execution_time_ms"]
        )
        
        # ==================== LOG QUERY ====================
        
        await QueryLogger.log_execution(
            tenant_id=tenant_id,
            query=query,
            sql=sql,
            result=execution_result,
            cached=cached,
            agent_id=agent_id
        )
        
        # ==================== RETURN RESPONSE ====================
        
        total_time_ms = int((time.time() - start_time) * 1000)
        
        return QueryResponse(
            success=True,
            data=execution_result["data"],
            sql=sql,  # Include SQL in response (client can see what was executed)
            metadata={
                "total_time_ms": total_time_ms,
                "cached": cached,
                "row_count": execution_result["row_count"],
                "execution_time_ms": execution_result["execution_time_ms"],
                "cache_time_saved_ms": execution_result["execution_time_ms"] if cached else 0,
                "layers_passed": ["layer1", "layer2", "layer3", "layer4", "layer5", "layer6"] if not cached else ["layer1", "layer2", "layer5", "layer6"]
            }
        )
        
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        return QueryResponse(
            success=False,
            error="Internal server error",
            metadata={
                "total_time_ms": int((time.time() - start_time) * 1000)
            }
        )


# ==================== HEALTH CHECK ====================

@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "QueryMax",
        "layers": {
            "layer1_input_validation": "✓",
            "layer2_sql_cache": "✓",
            "layer3_schema_rag": "✓",
            "layer4_llm": "✓",
            "layer5_ast_verification": "✓",
            "layer6_execution": "✓"
        }
    }


# ==================== CACHE MANAGEMENT ====================

@router.post("/cache/clear")
async def clear_cache(
    x_tenant_id: str = Header(..., description="Tenant ID")
):
    """Clear SQL cache for tenant"""
    sql_cache.clear_cache(x_tenant_id)
    return {"message": f"Cache cleared for tenant: {x_tenant_id}"}


@router.get("/cache/stats")
async def cache_stats(
    x_tenant_id: str = Header(..., description="Tenant ID")
):
    """Get cache statistics"""
    stats = sql_cache.get_cache_stats(x_tenant_id)
    return stats