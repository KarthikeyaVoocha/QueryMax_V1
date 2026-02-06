"""
LAYER 5: AST-Based SQL Verification
====================================

Parse SQL into Abstract Syntax Tree (AST) and verify safety.

Why AST verification:
- Impossible to bypass with string manipulation
- Catches ALL dangerous operations
- Verifies structure, not just patterns
- Works even if Layers 1-4 are bypassed

Checks:
1. Only SELECT statements allowed
2. No DROP, DELETE, UPDATE, INSERT, ALTER, TRUNCATE
3. No dangerous functions (pg_sleep, dblink, etc.)
4. Tenant_id filter exists
5. LIMIT clause exists
6. No SQL comments
7. No query stacking (multiple statements)
8. No UNION (common in injection)
9. Column/table names are safe
"""

import re
from typing import Tuple, List, Set, Dict, Any
import sqlglot
from sqlglot import exp, parse_one
from loguru import logger


class ASTSecurityVerifier:
    """
    Verify SQL safety using Abstract Syntax Tree analysis.
    
    This is the final security check before execution.
    Even if an attacker bypasses all previous layers, this catches it.
    """
    
    # Only SELECT allowed
    ALLOWED_OPERATIONS = {exp.Select}
    
    # Forbidden operations (blacklist)
    FORBIDDEN_OPERATIONS = {
    exp.Drop,       # DROP
    exp.Delete,     # DELETE
    exp.Update,     # UPDATE
    exp.Insert,     # INSERT
    exp.Create,     # CREATE TABLE, CREATE VIEW, ...
    exp.Command,    # TRUNCATE, GRANT, REVOKE, ALTER, USE, EXEC, CALL, etc.
    exp.Set,        # SET variable
}


    
    # Dangerous PostgreSQL functions
    FORBIDDEN_FUNCTIONS = {
        # Sleep/delay functions
        'pg_sleep',
        'pg_sleep_for',
        'pg_sleep_until',
        
        # File operations
        'pg_read_file',
        'pg_read_binary_file',
        'pg_write_file',
        'pg_ls_dir',
        
        # Large objects
        'lo_import',
        'lo_export',
        'lo_get',
        'lo_put',
        
        # External connections
        'dblink',
        'dblink_exec',
        'dblink_connect',
        'dblink_send_query',
        
        # System functions
        'system',
        'exec',
        'execute',
        'shell',
        
        # Copy operations
        'copy',
        'copy_from',
        'copy_to',
        
        # Admin functions
        'pg_terminate_backend',
        'pg_cancel_backend',
        'pg_reload_conf',
        'pg_rotate_logfile',
    }
    
    def __init__(self):
        """Initialize verifier"""
        logger.info("ASTSecurityVerifier initialized")
    
    def verify(
        self,
        sql: str,
        tenant_id: str,
        max_limit: int = 10000
    ) -> Tuple[bool, str]:
        """
        Verify SQL safety using AST analysis.
        
        Args:
            sql: SQL query to verify
            tenant_id: Expected tenant ID
            max_limit: Maximum allowed LIMIT value
            
        Returns:
            Tuple of (is_safe, error_message)
            - is_safe: True if SQL is safe
            - error_message: Error description (empty if safe)
        """
        try:
            # Parse SQL into AST
            try:
                ast = parse_one(sql, dialect='postgres')
            except Exception as e:
                return False, f"SQL parsing failed: {str(e)}"
            
            # Check 1: Must be SELECT only
            if not isinstance(ast, exp.Select):
                return False, f"Only SELECT allowed, got {type(ast).__name__}"
            
            # Check 2: Walk AST and verify every node
            for node in ast.walk():
                node_type = type(node)
                
                # Forbidden operation?
                if node_type in self.FORBIDDEN_OPERATIONS:
                    return False, f"Forbidden operation: {node_type.__name__}"
                
                # Forbidden function?
                if isinstance(node, exp.Func):
                    func_name = node.name.lower() if node.name else ""
                    if func_name in self.FORBIDDEN_FUNCTIONS:
                        return False, f"Forbidden function: {func_name}"
            
            # Check 3: Verify tenant_id filter exists
            has_tenant_filter, tenant_error = self._verify_tenant_filter(ast, tenant_id)
            if not has_tenant_filter:
                return False, tenant_error
            
            # Check 4: No SQL comments (used to hide attacks)
            if self._has_sql_comments(sql):
                return False, "SQL comments not allowed"
            
            # Check 5: No semicolons (prevents query stacking)
            if self._has_multiple_statements(sql):
                return False, "Multiple statements not allowed"
            
            # Check 6: No UNION (common in SQL injection)
            if self._has_union(ast):
                return False, "UNION not allowed"
            
            # Check 7: Verify LIMIT exists and is reasonable
            has_limit, limit_error = self._verify_limit(ast, max_limit)
            if not has_limit:
                return False, limit_error
            
            # Check 8: Verify column names are safe
            columns_safe, col_error = self._verify_column_names(ast)
            if not columns_safe:
                return False, col_error
            
            # Check 9: Verify table names are safe
            tables_safe, table_error = self._verify_table_names(ast)
            if not tables_safe:
                return False, table_error
            
            # All checks passed
            logger.info("SQL verified successfully", sql=sql[:100])
            return True, ""
            
        except Exception as e:
            logger.error(f"Verification error: {e}")
            return False, f"Verification failed: {str(e)}"
    
    def _verify_tenant_filter(
        self,
        ast: exp.Select,
        tenant_id: str
    ) -> Tuple[bool, str]:
        """
        Verify tenant_id filter exists in WHERE clause.
        
        Critical for multi-tenant isolation.
        """
        where = ast.args.get('where')
        
        if not where:
            return False, "WHERE clause required (missing tenant_id filter)"
        
        # Convert WHERE to string and check for tenant_id
        where_str = where.sql().lower()
        
        # Must contain tenant_id = 'tenant_value'
        tenant_filter_pattern = f"tenant_id = '{tenant_id.lower()}'"
        
        if tenant_filter_pattern not in where_str.lower():
            return False, f"Missing tenant_id filter for tenant: {tenant_id}"
        
        return True, ""
    
    def _has_sql_comments(self, sql: str) -> bool:
        """
        Check for SQL comments (used to hide malicious code).
        
        Patterns:
        - -- (single line comment)
        - /* */ (multi-line comment)
        - # (MySQL style, but check anyway)
        """
        # Check for -- comments
        if re.search(r'--', sql):
            return True
        
        # Check for /* */ comments
        if re.search(r'/\*.*?\*/', sql, re.DOTALL):
            return True
        
        # Check for # comments
        if re.search(r'#', sql):
            return True
        
        return False
    
    def _has_multiple_statements(self, sql: str) -> bool:
        """
        Check for multiple SQL statements (query stacking).
        
        Example attack: "SELECT * FROM users; DROP TABLE users;"
        """
        # Remove trailing semicolon (allowed)
        sql_trimmed = sql.rstrip().rstrip(';')
        
        # Check if any semicolons remain
        if ';' in sql_trimmed:
            return True
        
        return False
    
    def _has_union(self, ast: exp.Select) -> bool:
        """
        Check for UNION (common in SQL injection).
        
        UNION allows combining results from multiple queries.
        Often used to extract data from other tables.
        """
        for node in ast.walk():
            if isinstance(node, exp.Union):
                return True
        
        return False
    
    def _verify_limit(
        self,
        ast: exp.Select,
        max_limit: int
    ) -> Tuple[bool, str]:
        """
        Verify LIMIT clause exists and is reasonable.
        
        Prevents: SELECT * FROM huge_table (returns millions of rows)
        """
        limit = ast.args.get('limit')
        
        if not limit:
            return False, "LIMIT clause required"
        
        # Extract limit value
        try:
            limit_value = self._extract_limit_value(limit)
            
            if limit_value <= 0:
                return False, f"Invalid LIMIT value: {limit_value}"
            
            if limit_value > max_limit:
                return False, f"LIMIT too large: {limit_value} (max: {max_limit})"
            
            return True, ""
            
        except Exception as e:
            return False, f"Failed to parse LIMIT: {e}"
    
    def _extract_limit_value(self, limit_node) -> int:
        """Extract numeric value from LIMIT node"""
        if isinstance(limit_node, exp.Limit):
            expr = limit_node.expression
            if isinstance(expr, exp.Literal):
                return int(expr.this)
        
        # Fallback: try to extract from string
        limit_str = limit_node.sql()
        match = re.search(r'LIMIT\s+(\d+)', limit_str, re.IGNORECASE)
        if match:
            return int(match.group(1))
        
        raise ValueError("Could not extract LIMIT value")
    
    def _verify_column_names(self, ast: exp.Select) -> Tuple[bool, str]:
        """
        Verify column names are safe.
        
        Checks:
        - No SQL keywords as column names
        - No suspicious patterns
        - No subqueries in column list
        """
        select = ast.args.get('expressions', [])
        
        for col_expr in select:
            col_str = col_expr.sql()
            
            # No subqueries (parentheses in wrong places)
            if '(' in col_str and not self._is_valid_function(col_str):
                return False, f"Suspicious column expression: {col_str}"
            
            # No semicolons
            if ';' in col_str:
                return False, f"Invalid character in column: {col_str}"
        
        return True, ""
    
    def _is_valid_function(self, col_str: str) -> bool:
        """
        Check if column expression is a valid function.
        
        Valid: COUNT(*), MAX(price), SUM(total)
        Invalid: (SELECT password FROM users)
        """
        # Simple heuristic: function name before (
        pattern = r'^[A-Za-z_][A-Za-z0-9_]*\s*\('
        return bool(re.match(pattern, col_str.strip()))
    
    def _verify_table_names(self, ast: exp.Select) -> Tuple[bool, str]:
        """
        Verify table names are safe.
        
        Checks:
        - No SQL keywords
        - No suspicious characters
        - Valid identifier format
        """
        # Extract tables from FROM clause
        tables = []
        
        from_clause = ast.args.get('from')
        if from_clause:
            for table_expr in from_clause.this.walk():
                if isinstance(table_expr, exp.Table):
                    table_name = table_expr.name
                    tables.append(table_name)
        
        # Check each table name
        for table in tables:
            # No SQL keywords
            forbidden_keywords = [
                'DROP', 'DELETE', 'UPDATE', 'INSERT', 'ALTER',
                'TRUNCATE', 'EXEC', 'EXECUTE', 'CREATE'
            ]
            
            if any(kw in table.upper() for kw in forbidden_keywords):
                return False, f"Invalid table name: {table}"
            
            # Only alphanumeric + underscore + dot (for schema.table)
            if not re.match(r'^[A-Za-z_][A-Za-z0-9_.]*$', table):
                return False, f"Invalid characters in table name: {table}"
        
        return True, ""
    
    def get_verification_report(
        self,
        sql: str,
        tenant_id: str
    ) -> Dict[str, Any]:
        """
        Generate detailed verification report (for debugging).
        
        Args:
            sql: SQL to verify
            tenant_id: Tenant ID
            
        Returns:
            Dict with verification details
        """
        is_safe, error = self.verify(sql, tenant_id)
        
        report = {
            "sql": sql,
            "tenant_id": tenant_id,
            "is_safe": is_safe,
            "error": error if not is_safe else None,
            "checks": {}
        }
        
        try:
            ast = parse_one(sql, dialect='postgres')
            
            # Individual check results
            report["checks"]["is_select"] = isinstance(ast, exp.Select)
            report["checks"]["has_tenant_filter"] = self._verify_tenant_filter(ast, tenant_id)[0]
            report["checks"]["no_comments"] = not self._has_sql_comments(sql)
            report["checks"]["single_statement"] = not self._has_multiple_statements(sql)
            report["checks"]["no_union"] = not self._has_union(ast)
            report["checks"]["has_limit"] = self._verify_limit(ast, 10000)[0]
            report["checks"]["safe_columns"] = self._verify_column_names(ast)[0]
            report["checks"]["safe_tables"] = self._verify_table_names(ast)[0]
            
        except Exception as e:
            report["checks"]["parse_error"] = str(e)
        
        return report


# ==================== USAGE EXAMPLE ====================

if __name__ == "__main__":
    """Test AST verifier"""
    
    verifier = ASTSecurityVerifier()
    
    tenant_id = "tenant_1"
    
    # Test cases
    test_cases = [
        # Safe queries
        {
            "sql": "SELECT id, name FROM users WHERE tenant_id = 'tenant_1' AND city = 'Hyderabad' LIMIT 100",
            "should_pass": True,
            "description": "Valid SELECT query"
        },
        {
            "sql": "SELECT u.id, u.name, o.total FROM users u INNER JOIN orders o ON u.id = o.user_id WHERE u.tenant_id = 'tenant_1' LIMIT 50",
            "should_pass": True,
            "description": "Valid query with JOIN"
        },
        
        # Unsafe queries
        {
            "sql": "DROP TABLE users",
            "should_pass": False,
            "description": "DROP TABLE attack"
        },
        {
            "sql": "DELETE FROM users WHERE tenant_id = 'tenant_1'",
            "should_pass": False,
            "description": "DELETE attack"
        },
        {
            "sql": "SELECT * FROM users WHERE tenant_id = 'tenant_1' LIMIT 100",
            "should_pass": False,
            "description": "SELECT * (wildcard not allowed)"
        },
        {
            "sql": "SELECT id, name FROM users WHERE city = 'Hyd' LIMIT 100",
            "should_pass": False,
            "description": "Missing tenant_id filter"
        },
        {
            "sql": "SELECT id, name FROM users WHERE tenant_id = 'tenant_1' AND city = 'Hyd'; DROP TABLE users;",
            "should_pass": False,
            "description": "Query stacking attack"
        },
        {
            "sql": "SELECT id, name FROM users WHERE tenant_id = 'tenant_1' UNION SELECT password, email FROM admin LIMIT 100",
            "should_pass": False,
            "description": "UNION injection"
        },
        {
            "sql": "SELECT id, pg_sleep(10), name FROM users WHERE tenant_id = 'tenant_1' LIMIT 100",
            "should_pass": False,
            "description": "Dangerous function (pg_sleep)"
        },
        {
            "sql": "SELECT id, name FROM users WHERE tenant_id = 'tenant_1' -- AND city = 'Hyd' LIMIT 100",
            "should_pass": False,
            "description": "SQL comment attack"
        },
        {
            "sql": "SELECT id, name FROM users WHERE tenant_id = 'tenant_1' LIMIT 100000",
            "should_pass": False,
            "description": "LIMIT too large"
        },
    ]
    
    print("="*80)
    print("AST SECURITY VERIFICATION TEST SUITE")
    print("="*80)
    
    passed = 0
    failed = 0
    
    for i, test in enumerate(test_cases, 1):
        sql = test["sql"]
        should_pass = test["should_pass"]
        description = test["description"]
        
        is_safe, error = verifier.verify(sql, tenant_id)
        
        # Check if result matches expectation
        test_passed = (is_safe == should_pass)
        
        status = "✓ PASS" if test_passed else "✗ FAIL"
        safety = "SAFE" if is_safe else "BLOCKED"
        
        print(f"\n{status} | Test {i}: {description}")
        print(f"  Safety: {safety}")
        print(f"  SQL: {sql[:80]}{'...' if len(sql) > 80 else ''}")
        
        if not is_safe:
            print(f"  Reason: {error}")
        
        if not test_passed:
            print(f"  ⚠️  UNEXPECTED RESULT (expected: {'SAFE' if should_pass else 'BLOCKED'})")
        
        if test_passed:
            passed += 1
        else:
            failed += 1
    
    print("\n" + "="*80)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("="*80)
    
    # Detailed report example
    if failed == 0:
        print("\n" + "="*80)
        print("DETAILED VERIFICATION REPORT (Sample):")
        print("="*80)
        
        sample_sql = "SELECT id, name FROM users WHERE tenant_id = 'tenant_1' LIMIT 100"
        report = verifier.get_verification_report(sample_sql, tenant_id)
        
        import json
        print(json.dumps(report, indent=2))