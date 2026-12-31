
import pandas as pd
from pathlib import Path
import sqlite3

DATA_FOLDER = Path(r"C:\Users\jagad\Desktop\Ai based obd 2 telematics for real time vehicle monitoring system\Datasets\Raw")


def inspect_file(file_path):

    print("\n" + "=" * 70)
    print("FILE:", file_path.name)
    print("=" * 70)

    try:

        extension = file_path.suffix.lower()

        if extension == ".csv":
            df = pd.read_csv(file_path, nrows=10000)

        elif extension == ".xlsx":
            df = pd.read_excel(file_path, nrows=10000)

        elif extension == ".parquet":
            df = pd.read_parquet(file_path)
            df = df.head(10000)

        elif extension in [".db", ".sqlite"]:
            print("SQLite database detected.")

            connection = sqlite3.connect(file_path)

            tables = pd.read_sql_query(
                "SELECT name FROM sqlite_master WHERE type='table'",
                connection
            )

            print("\nTables:")
            print(tables)

            for table in tables["name"]:
                print("\nTable:", table)

                data = pd.read_sql_query(
                    f'SELECT * FROM "{table}" LIMIT 5',
                    connection
                )

                print(data)

            connection.close()
            return

        else:
            return

        print("\nDataset shape (inspected records):", df.shape)

        print("\nColumn names:")
        print(df.columns.tolist())

        print("\nFirst 5 records:")
        print(df.head())

        print("\nMissing values:")
        print(df.isnull().sum())

        print("\nData types:")
        print(df.dtypes)

    except Exception as error:
        print("Could not inspect file:", error)


for file in DATA_FOLDER.rglob("*"):

    if file.is_file():
        inspect_file(file)

print("\nDataset inspection completed.")
