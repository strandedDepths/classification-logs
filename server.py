# FastAPI server exposing the hybrid log classification pipeline as an HTTP endpoint.
# Clients upload a CSV file, receive back the same CSV enriched with a 'target_label' column.

import pandas as pd
import uvicorn
import numpy as np
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import FileResponse

from classify import classify

app = FastAPI()

@app.post("/classify/")
async def classify_logs(file: UploadFile):
    """
    POST /classify/

    Accepts a CSV file upload, runs the hybrid log classification pipeline
    on every row, and returns the enriched CSV as a file download.

    Expected CSV columns:
        - source      : the system that emitted the log (e.g. "LegacyCRM")
        - log_message : the raw log text to classify

    Added output column:
        - target_label : predicted category for each log entry

    Args:
        file (UploadFile): The uploaded CSV file from the HTTP request.

    Returns:
        FileResponse: The processed CSV file (resources/output.csv).

    Raises:
        HTTPException 400: If the file is not a CSV, or required columns are missing.
        HTTPException 500: If any unexpected error occurs during processing.
    """

    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="File must be a CSV.")
    
    try:
        # Read the uploaded CSV
        df = pd.read_csv(file.file)
        if "source" not in df.columns or "log_message" not in df.columns:
            raise HTTPException(status_code=400, detail="CSV must contain 'source' and 'log_message' columns.")

        # Run the hybrid classifier on each (source, log_message) pair
        df["target_label"] = classify(list(zip(df["source"], df["log_message"])))

        print("Dataframe:",df.to_dict())

        # Save the modified file
        output_file = "resources/output.csv"
        df.to_csv(output_file, index=False)
        print("File saved to output.csv")
        return FileResponse(output_file, media_type='text/csv')
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        file.file.close()
        # # Clean up if the file was saved
        # if os.path.exists("output.csv"):
        #     os.remove("output.csv")

if __name__ == "__main__":
    uvicorn.run(app,host='localhost',port=8000)