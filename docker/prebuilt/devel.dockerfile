ARG FROM_TAG=runtime-latest
ARG FROM_STAGE=builder
FROM espnet/espnet:${FROM_TAG} AS builder
LABEL maintainer="Nelson Yalta <nyalta21@gmail.com>"

WORKDIR /

ARG ESPNET_LOCATION=https://github.com/espnet/espnet

# Download ESPnet
RUN git clone ${ESPNET_LOCATION} && \
    cd espnet && \
    rm -rf docker egs2 test utils && \
    rm -rf .git

#### For local docker
FROM espnet/espnet:${FROM_TAG} AS builder_local
LABEL maintainer="Nelson Yalta <nyalta21@gmail.com>"

WORKDIR /

# IF using a local ESPnet repository, a temporary file containing the ESPnet git repo is copied over
ARG ESPNET_ARCHIVE=./espnet-local.tar
COPY  ${ESPNET_ARCHIVE} /espnet-local.tar

# Download ESPnet
RUN echo "Getting ESPnet sources from local repository, in temporary file: " ${ESPNET_ARCHIVE}
RUN mkdir /espnet
RUN tar xf espnet-local.tar -C /espnet/
RUN rm espnet-local.tar

RUN cd espnet && \
    rm -rf docker egs2 test utils


# For devel docker
FROM ${FROM_STAGE} AS devel

ARG CUDA_VER
ENV CUDA_VER=${CUDA_VER}

ARG TH_VERSION
ENV TH_VERSION=${TH_VERSION}

ENV PATH=/opt/miniforge/bin:${PATH}

# Install espnet
WORKDIR /espnet/tools

RUN if [ -z "${CUDA_VER}" ]; then \
        echo "Build without CUDA" && \
        MY_OPTS=; \
    else \
        echo "Build with CUDA ${CUDA_VER}" && \
        export CFLAGS="-I${CUDA_HOME}/include ${CFLAGS}" && \
        MY_OPTS="CUDA_VERSION=${CUDA_VER}" && \
        . ./setup_cuda_env.sh /usr/local/cuda;  \
    fi; \
    if [ ! -z "${TH_VERSION}" ]; then \
        MY_OPTS="${MY_OPTS} TH_VERSION=${TH_VERSION} "; \
    fi; \
    echo "Make with options ${MY_OPTS}" && \
    ln -s /opt/kaldi ./ && \
    rm -f activate_python.sh && touch activate_python.sh && \
    conda install -y conda "python=3.12" && \
    make KALDI=/opt/kaldi ${MY_OPTS} USE_CONDA=1 && \
    conda clean --all && \
    rm -f *.tar.*  && \
    pip cache purge

# run.sh mounts these packages from the checkout of the user. They are removed
# after the installation, because pip has to register them.
RUN rm -rf ../espnet* ../egs3

WORKDIR /
