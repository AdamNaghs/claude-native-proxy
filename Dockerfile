FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN useradd --create-home --uid 1000 app
WORKDIR /srv
COPY pyproject.toml ./
COPY app ./app
RUN pip install . && chown -R app /srv

USER app
# Sessions get their own temp dirs under /tmp; nothing else in the container is writable by the model
# (it has no tools that touch the filesystem at all).
ENV PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import os,urllib.request;urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health',timeout=4)"
CMD ["python", "-m", "app.main"]
