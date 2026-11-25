ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
ARG OFFLINE_BUILD=0
WORKDIR /app
COPY README.md pyproject.toml ./
COPY src/ src/
RUN if [ "$OFFLINE_BUILD" = 1 ]; then \
      python -m pip install --disable-pip-version-check --no-cache-dir --no-build-isolation --no-deps .; \
    else \
      python -m pip install --disable-pip-version-check --no-cache-dir .; \
    fi
RUN mkdir /state && chown 65532:65532 /state
USER 65532:65532
ENTRYPOINT ["gradmesh"]
