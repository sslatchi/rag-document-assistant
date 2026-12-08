FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN useradd --create-home --uid 10001 app
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY ragdocs ./ragdocs
COPY corpus ./corpus
RUN mkdir data && chown app data
USER app
EXPOSE 8000
CMD ["uvicorn", "ragdocs.api:app", "--host", "0.0.0.0", "--port", "8000"]
