from typing import Any

from crewai.tools import BaseTool
from pydantic import BaseModel, Field


try:
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False


class ClickHouseNL2SQLToolInput(BaseModel):
    sql_query: str = Field(
        title="SQL Query",
        description="The SQL query to execute on ClickHouse database.",
    )


class ClickHouseNL2SQLTool(BaseTool):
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
    tables: list = Field(default_factory=list)
    columns: dict = Field(default_factory=dict)
    args_schema: type[BaseModel] = ClickHouseNL2SQLToolInput

    def model_post_init(self, __context: Any) -> None:
        if not SQLALCHEMY_AVAILABLE:
            raise ImportError(
                "sqlalchemy is not installed. Please install it with `pip install crewai-tools[sqlalchemy]`"
            )

        try:
            import clickhouse_sqlalchemy  # noqa: F401
        except ImportError:
            raise ImportError(
                "clickhouse-sqlalchemy is not installed. Please install it with `pip install clickhouse-sqlalchemy`"
            )

        data = {}
        tables = self._fetch_available_tables()

        for table in tables:
            table_name = table.get("name", table.get("table_name", ""))
            if table_name:
                table_columns = self._fetch_all_available_columns(table_name)
                data[f"{table_name}_columns"] = table_columns

        self.tables = tables
        self.columns = data

    def _fetch_available_tables(self):
        return self.execute_sql(
            "SELECT name as table_name, database, engine FROM system.tables WHERE database != 'system' ORDER BY database, name"
        )

    def _fetch_all_available_columns(self, table_name: str):
        return self.execute_sql(
            f"SELECT name as column_name, type as data_type FROM system.columns WHERE table = '{table_name}' ORDER BY position"  # noqa: S608
        )

    def _run(self, sql_query: str):
        try:
            data = self.execute_sql(sql_query)
        except Exception as exc:
            data = (
                f"Based on these tables {self.tables} and columns {self.columns}, "
                "you can create ClickHouse SQL queries to retrieve data from the database. "
                f"Get the original request {sql_query} and the error {exc} and create the correct ClickHouse SQL query. "
                "Remember that ClickHouse uses different syntax than standard SQL in some cases."
            )

        return data

    def execute_sql(self, sql_query: str) -> list | str:
        if not SQLALCHEMY_AVAILABLE:
            raise ImportError(
                "sqlalchemy is not installed. Please install it with `pip install crewai-tools[sqlalchemy]`"
            )

        try:
            import clickhouse_sqlalchemy  # noqa: F401
        except ImportError:
            raise ImportError(
                "clickhouse-sqlalchemy is not installed. Please install it with `pip install clickhouse-sqlalchemy`"
            )

        engine = create_engine(self.db_uri)
        Session = sessionmaker(bind=engine)  # noqa: N806
        session = Session()
        try:
            result = session.execute(text(sql_query))
            session.commit()

            if result.returns_rows:  # type: ignore[attr-defined]
                columns = result.keys()
                return [
                    dict(zip(columns, row, strict=False)) for row in result.fetchall()
                ]
            return f"Query {sql_query} executed successfully"

        except Exception as e:
            session.rollback()
            raise e

        finally:
            session.close()

