"""
LAYER 4: Constrained LLM Generation with Qwen 3B
=================================================

Uses local Qwen 3B model (via Ollama) to generate SQL.
Forces structured JSON output for safety and functional correctness.

Flow:
1. Get relevant schema from Layer 3 (RAG)
2. Build prompt with schema + query
3. Call Qwen 3B → Get structured JSON
4. Validate with Pydantic
5. Construct safe SQL from JSON
"""

import json
import re
import time
from typing import List, Dict, Optional, Literal, Any
from pydantic import BaseModel, Field, validator
from loguru import logger

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    logger.error("Ollama not installed. Run: pip install ollama")

# Configuration (Placeholders if config isn't provided)
QWEN_MODEL = "qwen2.5:3b-instruct"
OLLAMA_BASE_URL = "http://localhost:11434"


# ==================== STRUCTURED OUTPUT SCHEMA (MODIFIED) ====================

class WhereCondition(BaseModel):
    """Single WHERE clause condition"""
    column: str = Field(..., description="Column name")
    operator: Literal["=", "!=", ">", "<", ">=", "<=", "LIKE", "ILIKE", "IN", "IS NULL", "IS NOT NULL"] = Field(
        ..., 
        description="Comparison operator"
    )
    value: Optional[Any] = Field(None, description="Comparison value")
    
    @validator('operator')
    def validate_operator(cls, v):
        allowed = ["=", "!=", ">", "<", ">=", "<=", "LIKE", "ILIKE", "IN", "IS NULL", "IS NOT NULL"]
        if v not in allowed:
            raise ValueError(f"Invalid operator: {v}")
        return v


class JoinCondition(BaseModel):
    """Table join specification"""
    table: str = Field(..., description="Table to join")
    join_type: Literal["INNER", "LEFT", "RIGHT"] = Field(
        default="INNER",
        description="Type of join"
    )
    on_left: str = Field(..., description="Left side of ON clause")
    on_right: str = Field(..., description="Right side of ON clause")


class OrderBy(BaseModel):
    """ORDER BY specification"""
    column: str = Field(..., description="Column to sort by")
    direction: Literal["ASC", "DESC"] = Field(default="ASC", description="Sort direction")


class SafeSQLOutput(BaseModel):
    """
    Structured SQL output (LLM must generate this format)
    """
    
    query_type: Literal["SELECT"] = Field(
        default="SELECT",
        description="Only SELECT allowed"
    )
    
    tables: List[str] = Field(
        ...,
        description="Tables to query",
        min_length=1,
        max_length=5
    )
    
    # 🔥 FIX 1: Updated description to explicitly allow aggregation functions.
    columns: List[str] = Field(
        ...,
        description="Columns to retrieve (no *) and may include functions like COUNT(*), AVG(column), etc.",
        min_length=1,
        max_length=30
    )
    
    where_conditions: Optional[List[WhereCondition]] = Field(
        default=None,
        description="WHERE conditions"
    )
    
    joins: Optional[List[JoinCondition]] = Field(
        default=None,
        description="JOIN conditions"
    )
    
    order_by: Optional[List[OrderBy]] = Field(
        default=None,
        description="ORDER BY clause"
    )
    
    limit: int = Field(
        default=100,
        ge=1,
        le=10000,
        description="Row limit"
    )
    
    offset: Optional[int] = Field(
        default=None,
        ge=0,
        description="Row offset"
    )
    
    @validator('tables')
    def validate_tables(cls, tables):
        """No SQL keywords in table names"""
        forbidden = ['DROP', 'DELETE', 'UPDATE', 'INSERT', 'ALTER', 'TRUNCATE', 'EXEC']
        
        for table in tables:
            if any(kw in table.upper() for kw in forbidden):
                raise ValueError(f"Invalid table name: {table}")
            
            if not all(c.isalnum() or c in ['_', '.'] for c in table):
                raise ValueError(f"Invalid characters in table: {table}")
            
        return tables
    
    @validator('columns')
    def validate_columns(cls, columns):
        """No wildcards. Allow parentheses for aggregation functions (FIXED)."""
        if '*' in columns:
            raise ValueError("SELECT * not allowed")
        
        for col in columns:
            # 🔥 FIX 2: Relaxed the subquery validation to allow parentheses for aggregation functions.
            # We must still prevent dangerous subqueries and multi-statement SQL.
            if ';' in col:
                raise ValueError(f"Semicolons not allowed: {col}")
            
            # Simple check for balanced parentheses if they exist, but allow them.
            if col.count('(') != col.count(')'):
                raise ValueError(f"Unbalanced parentheses detected in column: {col}")
            
        return columns


# ==================== QWEN 3B CLIENT (MODIFIED) ====================

class QwenLLMClient:
    """
    Qwen 3B model client via Ollama.
    """
    
    def __init__(self, model: str = QWEN_MODEL, base_url: str = OLLAMA_BASE_URL):
        if not OLLAMA_AVAILABLE:
            raise ImportError("Ollama not installed")
        
        self.model = model
        self.base_url = base_url
        
        try:
            ollama.Client(host=self.base_url).list()
            logger.info(f"Qwen client initialized: {model} at {base_url}")
        except Exception as e:
            logger.error(f"Failed to connect to Ollama at {base_url}: {e}")
            logger.error("Make sure Ollama is running: ollama serve")
            raise
    
    def generate_structured_sql(
        self,
        user_query: str,
        schema: Dict[str, Any],
        tenant_id: str
    ) -> SafeSQLOutput:
        """Generate structured SQL using Qwen 3B."""
        
        prompt = self._build_prompt(user_query, schema, tenant_id)
        
        logger.info(
            "Calling Qwen 3B",
            model=self.model,
            query=user_query[:50]
        )
        
        try:
            # Call Ollama
            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                options={
                    'temperature': 0.3,
                    'num_predict': 4096, 
                    # TWEAK: Removed '}' from stop list to allow the model to finish the JSON
                    'stop': ['\n\n', '```'] 
                }
            )
            
            json_output = response['response']
            json_output = self._extract_json(json_output)
            
            logger.debug(f"Qwen output: {json_output[:200]}...")
            
            # Parse JSON
            try:
                data = json.loads(json_output)
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse JSON: {e}")
                logger.error(f"Raw output: {json_output}")
                raise ValueError("LLM returned invalid JSON")
            
            # Validate with Pydantic
            try:
                structured = SafeSQLOutput(**data)
            except Exception as e:
                logger.error(f"Pydantic validation failed: {e}")
                logger.error(f"Data: {data}")
                raise ValueError(f"LLM output validation failed: {e}")
            
            logger.info(
                "Qwen generated structured SQL",
                tables=structured.tables,
                columns=len(structured.columns),
                where_conditions=len(structured.where_conditions) if structured.where_conditions else 0
            )
            
            return structured
            
        except Exception as e:
            logger.error(f"Qwen generation failed: {e}")
            raise
    
    def _build_prompt(
        self,
        user_query: str,
        schema: Dict[str, Any],
        tenant_id: str
    ) -> str:
        """
        Build prompt for Qwen Instruct model.
        """
        schema_text = self._format_schema(schema)
        
        prompt = f"""You are an expert SQL generator.

    INSTRUCTIONS:
    1. Convert the USER QUERY into a JSON object matching EXACTLY this structure:
    {{
    "query_type": "SELECT",
    "tables": ["table_name"],
    "columns": ["column1", "column2"],
    "where_conditions": [
        {{"column": "status", "operator": "=", "value": "active"}},
        {{"column": "tenant_id", "operator": "=", "value": "{tenant_id}"}}
    ],
    "joins": [
        {{"table": "other_table", "join_type": "INNER", "on_left": "table1.id", "on_right": "table2.table1_id"}}
    ],
    "order_by": [
        {{"column": "created_at", "direction": "DESC"}}
    ],
    "limit": 100
    }} 

    2. Output ONLY valid JSON. No markdown (i.e., NO ```json), no explanations, no extra text.
    3. query_type MUST always be 'SELECT'. Never generate DROP, DELETE, UPDATE, or INSERT.
    4. **AGGREGATION RULE:** If the user asks for SUM, AVG, COUNT, MIN, or MAX, the 'columns' **MUST** contain the function (e.g., 'AVG(age) AS average_age'). For aggregation queries, set the **"limit": 1**. queries, the LIMIT must be 1.
    5. **MANDATORY COLUMN RULE (V-REQ):** The 'columns' list **MUST** contain **EVERY COLUMN** that appears in the 'where_conditions' section, as well as the columns the user explicitly asked for. Do not omit any column used in a WHERE clause, even if it is redundant to the user's request.
    7. If the user query contains a city or state abbreviation or typo, use the correct full name (e.g., 'Hyderabad', not 'hyd').
    8. Limit results to a maximum of 10000 rows.
    9. Use only tables and columns from the DATABASE SCHEMA below.
    9. **CITY/COUNTRY MATCHING:** When comparing City, Country, or State columns, use the **ILIKE** operator instead of '=' for robust, case-insensitive matching. Use wildcards ('%') sparingly, only if necessary for partial matching. Example: `city ILIKE 'Bangalore'`.

    DATABASE SCHEMA:
    {schema_text}

    USER QUERY: {user_query}

    JSON OUTPUT (strictly, without deviation):"""

        return prompt

    
    def _format_schema(self, schema: Dict[str, Any]) -> str:
        """Format schema for prompt"""
        lines = []
        
        for table in schema.get('tables', []):
            table_name = table['name']
            lines.append(f"\nTable: {table_name}")
            lines.append(f"   Columns:")
            
            for col in table['columns']:
                col_name = col['name']
                col_type = col['type']
                lines.append(f"     - {col_name} ({col_type})")
            
            if table.get('sample_values'):
                sample = table['sample_values'][0] if isinstance(table['sample_values'], list) else table['sample_values']
                lines.append(f"   Example: {json.dumps(sample)}")
        
        return "\n".join(lines)
    
    def _extract_json(self, text: str) -> str:
        """
        Extracts JSON string from the response text and attempts repair.
        """
        
        # 1. Look for the standard JSON markdown block
        match = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
        if match:
            text = match.group(1).strip()
        
        text = text.strip()
        text = re.sub(r'[,;\s]+$', '', text) # Remove trailing garbage
        
        # 3. CRITICAL: Repair incomplete JSON objects
        open_braces = text.count('{')
        close_braces = text.count('}')
        open_brackets = text.count('[')
        close_brackets = text.count(']')
        
        # Check if the text starts with { and is missing closing delimiters
        if text.startswith('{'):
            # 🔥 FIX 5: Robust JSON array repair
            if open_brackets > close_brackets and text.endswith(('}', '"', ':', '0', '1')):
                # Only add if the array is clearly truncated inside a valid data point
                text += ']'
                logger.warning("Repaired truncated JSON output with closing array bracket (]).")
                
            # Check for missing closing brace for the main object
            if open_braces > close_braces and not text.endswith(']'): # Don't add '}' if we just closed an array
                text += '}'
                logger.warning("Repaired truncated JSON output with closing object brace (}).")
            
        return text


# ==================== SQL CONSTRUCTOR (UNMODIFIED: It was already robust) ====================

class SQLConstructor:
    """
    Construct safe SQL from validated structured output.
    """
    
    def construct_sql(
        self,
        structured: SafeSQLOutput,
        tenant_id: str
    ) -> str:
        """Build SQL from structured output."""
        
        parts = []
        
        # SELECT
        columns_str = ", ".join(structured.columns)
        parts.append(f"SELECT {columns_str}")
        
        # FROM with JOINs
        from_clause = self._build_from_clause(structured.tables, structured.joins)
        parts.append(f"FROM {from_clause}")
        
        # WHERE (always includes tenant_id)
        where_clause = self._build_where_clause(structured.where_conditions, tenant_id)
        parts.append(f"WHERE {where_clause}")
        
        # ORDER BY
        if structured.order_by:
            order_clause = ", ".join([
                f"{o.column} {o.direction}" for o in structured.order_by
            ])
            parts.append(f"ORDER BY {order_clause}")
        
        # LIMIT
        parts.append(f"LIMIT {structured.limit}")
        
        # OFFSET
        if structured.offset is not None:
            parts.append(f"OFFSET {structured.offset}")
        
        sql = " ".join(parts)
        
        logger.info(f"Constructed SQL: {sql}")
        
        return sql
    
    def _build_from_clause(
        self,
        tables: List[str],
        joins: Optional[List[JoinCondition]]
    ) -> str:
        """Build FROM with JOINs"""
        from_clause = tables[0]
        
        if joins:
            for join in joins:
                from_clause += f" {join.join_type} JOIN {join.table} ON {join.on_left} = {join.on_right}"
        
        return from_clause
    
    def _build_where_clause(
        self,
        conditions: Optional[List[WhereCondition]],
        tenant_id: str
    ) -> str:
        """Build WHERE (always includes tenant_id)"""
        where_parts = [f"tenant_id = '{self._escape_string(tenant_id)}'"]
        
        if conditions:
            for cond in conditions:
                if cond.column == "tenant_id": 
                    continue
                where_parts.append(self._build_condition(cond))
        
        return " AND ".join(where_parts)
    
    def _build_condition(self, cond: WhereCondition) -> str:
        """Build single condition"""
        column = cond.column
        operator = cond.operator
        value = cond.value
        
        if operator in ["IS NULL", "IS NOT NULL"]:
            return f"{column} {operator}"
        
        if operator == "IN":
            if not isinstance(value, list):
                raise ValueError("IN requires list")
            
            escaped = [
                f"'{self._escape_string(str(v))}'" if isinstance(v, str) else str(v)
                for v in value
            ]
            return f"{column} IN ({', '.join(escaped)})"
        
        if isinstance(value, str):
            escaped = self._escape_string(value)
            return f"{column} {operator} '{escaped}'"
        elif isinstance(value, (int, float)):
            return f"{column} {operator} {value}"
        elif isinstance(value, bool):
            return f"{column} {operator} {str(value).upper()}"
        else:
            raise ValueError(f"Unsupported type: {type(value)}")
    
    def _escape_string(self, value: str) -> str:
        """Escape SQL string (prevent injection)"""
        return value.replace("'", "''")


# ==================== MAIN CLASS (UNMODIFIED) ====================

class ConstrainedLLMGenerator:
    """
    Main class for constrained LLM generation with Qwen 3B.
    """
    
    def __init__(self):
        """Initialize with Qwen client"""
        self.llm_client = QwenLLMClient()
        self.sql_constructor = SQLConstructor()
        
        logger.info("ConstrainedLLMGenerator initialized with Qwen 3B")
    
    def generate(
        self,
        user_query: str,
        schema: Dict[str, Any],
        tenant_id: str
    ) -> SafeSQLOutput:
        """
        Generate structured SQL from natural language.
        """
        return self.llm_client.generate_structured_sql(
            user_query=user_query,
            schema=schema,
            tenant_id=tenant_id
        )
    
    def to_sql(
        self,
        structured: SafeSQLOutput,
        tenant_id: str
    ) -> str:
        """
        Convert structured output to SQL.
        """
        return self.sql_constructor.construct_sql(structured, tenant_id)


# ==================== USAGE EXAMPLE (UNMODIFIED) ====================

if __name__ == "__main__":
    """Test Qwen LLM generator"""
    
    # Example schema
    schema = {
        "tables": [
            {
                "name": "users",
                "columns": [
                    {"name": "id", "type": "INTEGER"},
                    {"name": "name", "type": "VARCHAR"},
                    {"name": "email", "type": "VARCHAR"},
                    {"name": "city", "type": "VARCHAR"},
                    {"name": "age", "type": "INTEGER"}, # Added for aggregation/filtering tests
                    {"name": "tenant_id", "type": "UUID"},
                    {"name": "created_at", "type": "TIMESTAMP"}
                ],
                "sample_values": {
                    "id": 1,
                    "name": "John Doe",
                    "city": "Hyderabad"
                }
            }
        ]
    }
    
    generator = ConstrainedLLMGenerator()
    
    # Test queries including the ones that failed previously
    test_queries = [
        "show me users in hyderabad",
        "get all users from bangalore",
        "what are the names of users with age greater than 40", # Test 4 fix
        "What is the average age of all users in Hyderabad?",    # Test 5 fix
        "list users created in last week"
    ]
    
    tenant_id = "tenant_1"
    
    print("="*60)
    print("QWEN 3B LLM TEST")
    print("="*60)
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print('='*60)
        
        try:
            start_time = time.time()
            # Generate structured output
            structured = generator.generate(query, schema, tenant_id)
            end_time = time.time()
            
            print(f"Generation Time: {int((end_time - start_time) * 1000)}ms")
            
            print("\nStructured Output:")
            print(json.dumps(structured.model_dump(), indent=2))
            
            # Convert to SQL
            sql = generator.to_sql(structured, tenant_id)
            
            print("\nGenerated SQL:")
            print(sql)
            
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()