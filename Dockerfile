FROM python:3.11-slim AS builder

ARG SWEEP_PORTABLE=ON
WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml setup.py MANIFEST.in README.md LICENSE CMakeLists.txt ./
COPY include ./include
COPY src ./src
COPY sweep ./sweep
COPY synaptic_fold ./synaptic_fold

RUN cmake -S . -B /build/cmake-build -DSWEEP_PORTABLE=${SWEEP_PORTABLE} -DSWEEP_ENABLE_CUDA=OFF \
    && cmake --build /build/cmake-build --config Release \
    && mkdir -p /build/native-lib \
    && find /build/cmake-build -maxdepth 2 \( -name "libsweep*.so*" -o -name "libsweep*.dylib" \) -exec cp -P {} /build/native-lib/ \; \
    && pip wheel --no-deps --wheel-dir /build/wheels .

FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH}

COPY --from=builder /build/native-lib/* /usr/local/lib/
COPY --from=builder /build/wheels/*.whl /tmp/

RUN ldconfig \
    && pip install --no-cache-dir /tmp/*.whl \
    && rm -f /tmp/*.whl

EXPOSE 11434

ENTRYPOINT ["sweep"]
CMD ["--help"]
