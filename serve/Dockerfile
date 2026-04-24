# Use a lighter image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy only requirements first (for caching)
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project
COPY serve/app.py ./serve/app.py
COPY saved_models ./saved_models
COPY data ./data

# Expose Streamlit port
EXPOSE 8501

# Run Streamlit app
CMD ["streamlit", "run", "serve/app.py", "--server.port=8501", "--server.address=0.0.0.0"]