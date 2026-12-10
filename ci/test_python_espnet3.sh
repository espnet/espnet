#!/usr/bin/env bash

. tools/activate_python.sh
. tools/extra_path.sh

set -euo pipefail

# Repository-wide, including the full docstring rules for espnet3 and splet/.
# splet/ rides along with espnet3's job rather than having one of its own:
# it is small, it has no dependency on ESPnet, and it is meant to be
# extracted into its own repository (espnet/espnet#6760), at which point it
# takes its CI with it.
echo "::group::=== Run ruff ==="
"$(dirname $0)"/test_ruff.sh
echo "::endgroup::"

# It will set default timeout to 10.0 seconds for each test.
# If the test is marked with @pytest.mark.execution_timeout,
# the value in the mark will be used as the timeout value.
echo "::group::=== Run pytest ==="
# test/ci holds the tests of ci/ scripts, such as the integration checker;
# test/doc those of doc/ scripts, such as make_release.py
# test/egs3 includes the stage layout check for all shipped ESPnet3 recipes.
pytest -q --execution-timeout 10.0 --timeouts-order moi \
    test/espnet3/ test/egs3/ test/ci/ test/doc/ test/splet/
echo "::endgroup::"

echo "::group::=== Report ==="
coverage report
coverage xml
echo "::endgroup::"
