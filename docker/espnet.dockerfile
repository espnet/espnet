ARG FROM_TAG=cpu-latest
# For cuda-based images, The distribution will include cuda
FROM espnet/espnet:${FROM_TAG}
LABEL maintainer="Nelson Yalta <nyalta21@gmail.com>"

ARG THIS_USER=root
ARG THIS_UID=0
ARG EXTRA_LIBS=false
ARG PIP_EXTRAS=

# Many recipes, including mini_an4, read SPHERE files, and the image has no sph2pipe
RUN cd /espnet/tools && make sph2pipe

# Add extra libraries (VC/TTS)
RUN if [ "${EXTRA_LIBS}" = true ]; then \
        cd /espnet/tools && make extra; \
    fi

# Add the extras of pyproject.toml, e.g., PIP_EXTRAS=asr,st
# espnet is already installed, so pip adds only the packages that are missing.
RUN if [ -n "${PIP_EXTRAS}" ]; then \
        python3 -m pip install --no-cache-dir "espnet[${PIP_EXTRAS}]"; \
    fi

# Add user to container
# The Ubuntu image has the user "ubuntu" with UID 1000, the usual UID of the
# first user of a host, so useradd fails unless it is removed.
RUN if [ "${THIS_UID}" != 0 ]; then \
        if id ubuntu > /dev/null 2>&1; then userdel -r ubuntu; fi; \
        useradd -m -r -u "${THIS_UID}" -g root "${THIS_USER}"; \
    fi

USER ${THIS_USER}
WORKDIR /
