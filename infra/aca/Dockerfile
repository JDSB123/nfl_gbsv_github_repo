# NFL batch image for the Container Apps Jobs (model runs and training).
# Build context = the CI-validated release package (gbsv-nfl-function.zip extracted),
# so the image carries exactly the files and verified release_manifest.json that the
# Function App runs. See scripts/ado/deploy_batch_jobs.sh.
FROM python:3.14-slim-bookworm

ARG SOURCE_REVISION=unknown
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    ACCEPT_EULA=Y \
    PYTHONPATH=/app/src:/app \
    GBSV_NFL_SOURCE_REVISION=${SOURCE_REVISION}

# Microsoft ODBC Driver 18 (pyodbc -> Azure SQL, same driver as the Functions image).
# The ldd guard fails the build if the driver cannot load (autoremove once dropped
# libgssapi-krb5-2, which only curl had pulled in).
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl gnupg ca-certificates \
    && curl -fsSL https://packages.microsoft.com/keys/microsoft.asc \
        | gpg --dearmor -o /usr/share/keyrings/microsoft-prod.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/microsoft-prod.gpg] https://packages.microsoft.com/debian/12/prod bookworm main" \
        > /etc/apt/sources.list.d/mssql-release.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends msodbcsql18 unixodbc libgssapi-krb5-2 libgomp1 \
    && apt-mark manual libgssapi-krb5-2 \
    && apt-get purge -y curl gnupg \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/* \
    && ldd /opt/microsoft/msodbcsql18/lib64/libmsodbcsql-18.*.so.* > /tmp/odbc-ldd.txt \
    && ! grep -q "not found" /tmp/odbc-ldd.txt \
    && rm /tmp/odbc-ldd.txt

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --require-hashes --no-deps -r /app/requirements.txt \
    && python -c "import pyodbc; assert 'ODBC Driver 18 for SQL Server' in pyodbc.drivers()"

# Runtime files exactly as validated (release manifest is verified at runtime).
COPY . /app
RUN rm -f /app/Dockerfile \
    && useradd --create-home --uid 10001 nfl \
    && mkdir -p /tmp/gbsv-nfl-data \
    && chown -R nfl /tmp/gbsv-nfl-data
USER nfl

ENTRYPOINT ["python", "-m", "gbsv_nfl.batch_job"]
CMD ["selfcheck"]
