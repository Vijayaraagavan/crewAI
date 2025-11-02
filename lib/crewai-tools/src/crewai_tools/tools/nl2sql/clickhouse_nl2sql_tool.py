from contextlib import contextmanager
from typing import Any

from crewai.tools import BaseTool
from pydantic import BaseModel, Field


try:
    from sqlalchemy import Engine, create_engine, text
    from sqlalchemy.orm import Session, sessionmaker

    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False
    Engine = None  # type: ignore
    Session = None  # type: ignore

# Constants
SYSTEM_DATABASE = "system"
TABLES_QUERY = (
    "SELECT name as table_name, database, engine "
    "FROM system.tables "
    "WHERE database != :system_db "
    "ORDER BY database, name"
)
COLUMNS_QUERY = (
    "SELECT name as column_name, type as data_type "
    "FROM system.columns "
    "WHERE table = :table_name "
    "ORDER BY position"
)


class ClickHouseNL2SQLToolInput(BaseModel):
    """Input schema for ClickHouse NL2SQL tool."""

    sql_query: str = Field(
        title="SQL Query",
        description="The SQL query to execute on ClickHouse database.",
    )


class ClickHouseNL2SQLTool(BaseTool):
    """Tool for converting natural language to ClickHouse SQL and executing queries."""

    name: str = "ClickHouse NL2SQL Tool"
    description: str = (
        "Converts natural language to ClickHouse SQL queries and executes them. "
        "This tool is specifically designed for ClickHouse databases and uses "
        "ClickHouse-specific system tables for metadata queries."
    )
    db_uri: str = Field(
        title="Database URI",
        description=(
            "The URI of the ClickHouse database to connect to. "
            "Format: clickhouse://user:password@host:port/database "
            "or clickhouse+native://user:password@host:port/database"
        ),
    )
    tables: list[dict[str, Any]] = Field(default_factory=list)
    columns: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    args_schema: type[BaseModel] = ClickHouseNL2SQLToolInput

    def __init__(self, **data: Any) -> None:
        """Initialize the ClickHouse NL2SQL tool."""
        super().__init__(**data)
        # Private attributes for engine and session factory caching
        self._engine: Engine | None = None
        self._session_factory: Any = None

    def _validate_dependencies(self) -> None:
        """Validate that required dependencies are installed."""
        if not SQLALCHEMY_AVAILABLE:
            raise ImportError(
                "sqlalchemy is not installed. "
                "Please install it with `pip install crewai-tools[sqlalchemy]`"
            )

        try:
            import clickhouse_sqlalchemy  # noqa: F401
        except ImportError:
            raise ImportError(
                "clickhouse-sqlalchemy is not installed. "
                "Please install it with `pip install clickhouse-sqlalchemy`"
            )

    def _get_engine(self) -> Engine:
        """Get or create the database engine."""
        if self._engine is None:
            self._validate_dependencies()
            self._engine = create_engine(self.db_uri)
            self._session_factory = sessionmaker(bind=self._engine)
        return self._engine

    @contextmanager
    def _get_session(self):
        """Context manager for database sessions."""
        if self._session_factory is None:
            self._get_engine()

        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def model_post_init(self, __context: Any) -> None:
        """Initialize tool after model creation."""
        self._validate_dependencies()
        self._load_schema_metadata()

    def _load_schema_metadata(self) -> None:
        """Load database schema metadata (tables and columns)."""
        tables = self._fetch_available_tables()
        columns_data: dict[str, list[dict[str, Any]]] = {}

        for table in tables:
            table_name = table.get("name") or table.get("table_name", "")
            if table_name:
                table_columns = self._fetch_available_columns(table_name)
                columns_data[f"{table_name}_columns"] = table_columns

        self.tables = tables
        self.columns = columns_data

    def _fetch_available_tables(self) -> list[dict[str, Any]]:
        """Fetch available tables from the database."""
        return self.execute_sql(TABLES_QUERY, {"system_db": SYSTEM_DATABASE})

    def _fetch_available_columns(self, table_name: str) -> list[dict[str, Any]]:
        """Fetch available columns for a specific table."""
        return self.execute_sql(COLUMNS_QUERY, {"table_name": table_name})

    def _run(self, sql_query: str) -> list[dict[str, Any]] | str:
        """Execute the SQL query and return results or error guidance."""
        try:
            return self.execute_sql(sql_query)
        except Exception as exc:
            return self._format_error_guidance(sql_query, exc)

    def _format_error_guidance(
        self, sql_query: str, error: Exception
    ) -> str:
        """Format error message with guidance for correcting the query."""
        return (
            f"Based on these tables {self.tables} and columns {self.columns}, "
            "you can create ClickHouse SQL queries to retrieve data from the database. "
            f"The original request was: {sql_query} "
            f"The error encountered was: {error} "
            "Please create the correct ClickHouse SQL query. "
            "Remember that ClickHouse uses different syntax than standard SQL in some cases."
        )

    def execute_sql(
        self, sql_query: str, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]] | str:
        """
        Execute a SQL query on the ClickHouse database.

        Args:
            sql_query: The SQL query to execute
            parameters: Optional dictionary of parameters for parameterized queries

        Returns:
            List of dictionaries containing query results, or success message string
        """
        self._validate_dependencies()

        with self._get_session() as session:
            try:
                if parameters:
                    result = session.execute(
                        text(sql_query), parameters
                    )
                else:
                    result = session.execute(text(sql_query))

                if result.returns_rows:  # type: ignore[attr-defined]
                    columns = result.keys()
                    return [
                        dict(zip(columns, row, strict=False))
                        for row in result.fetchall()
                    ]

                return f"Query executed successfully"

            except Exception as e:
                raise RuntimeError(
                    f"Failed to execute SQL query: {sql_query}. Error: {e}"
                ) from e
