#!/bin/bash
# Build every solver binary into solver/bin.
#
#   CXX=g++ ./build.sh                      Linux, GCC (the production toolchain)
#   CXX=/opt/homebrew/opt/gcc/bin/g++-16 ./build.sh     macOS, Homebrew GCC
#
# The compiler must be GCC with libstdc++. Apple clang (and any libc++ build)
# compiles and runs, but its std::poisson_distribution and
# std::normal_distribution consume the random stream differently, so it draws
# other bubble catalogues and does not reproduce data/precise and data/fast.
# (The validation ensemble comes out the same with either compiler.)
#
# Optional variables:
#   PROD_FLAGS      flags of the ball solver (default -O3 -march=native, the
#                   flags of the production builds)
#   CAT_FLAGS       flags of the catalogue generator (default -O2 -ffp-contract=off:
#                   the production build was -O2 on x86-64 without FMA, and
#                   -ffp-contract=off keeps an arm64 build from fusing multiply-adds)
#   EXTRA_FLAGS     extra flags for every build. On macOS with Homebrew GCC and
#                   a newer SDK, "-I stubinc" lets GCC parse the SDK headers.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CXX=${CXX:-g++}
PROD_FLAGS=${PROD_FLAGS:--O3 -march=native}
CAT_FLAGS=${CAT_FLAGS:--O2 -ffp-contract=off}
EXTRA_FLAGS=${EXTRA_FLAGS:-}
if [ "$(uname)" = "Darwin" ] && [ -z "$EXTRA_FLAGS" ]; then EXTRA_FLAGS="-I $HERE/stubinc"; fi
if "$CXX" --version 2>/dev/null | grep -qi clang; then
  echo "WARNING: $CXX is clang. The ball solver and the catalogue generator will not"
  echo "         reproduce the published catalogues. Use GCC (see the README)."
fi
mkdir -p "$HERE/bin"
B="$HERE/bin"

echo "== ball solver, scenario B   -> bin/binPTL_conv"
(cd "$HERE/production" && $CXX $PROD_FLAGS -std=c++17 -pthread $EXTRA_FLAGS \
    main_PT_Lscan.cpp functions.cpp basics.cpp -o "$B/binPTL_conv")

echo "== ball solver, scenario A   -> bin/binPTL_conv_A"
(cd "$HERE/production" && $CXX $PROD_FLAGS -std=c++17 -pthread -DSCEN_A $EXTRA_FLAGS \
    main_PT_Lscan.cpp functions_A_conv.cpp basics.cpp -o "$B/binPTL_conv_A")

echo "== catalogue generator, A    -> bin/binGlobal_A"
(cd "$HERE/catalogue" && $CXX $CAT_FLAGS -std=c++17 -pthread $EXTRA_FLAGS \
    src_A/main_CL_global.cpp src_A/functions.cpp src_A/basics.cpp -o "$B/binGlobal_A")

echo "== catalogue generator, B    -> bin/binGlobal_B"
(cd "$HERE/catalogue" && $CXX $CAT_FLAGS -std=c++17 -pthread $EXTRA_FLAGS -Isrc_B -Isrc_A \
    src_A/main_CL_global.cpp src_B/functions.cpp src_A/basics.cpp -o "$B/binGlobal_B")

echo "== catalogue generator, A with the wall-energy dump -> bin/binGlobal_A_siggam"
T=$(mktemp -d)
cp "$HERE"/catalogue/src_A/* "$T/"
(cd "$T" && patch -s -p0 < "$HERE/catalogue/sigmagamma_dump.patch" \
    && $CXX $CAT_FLAGS -std=c++17 -pthread $EXTRA_FLAGS \
       main_CL_global.cpp functions.cpp basics.cpp -o "$B/binGlobal_A_siggam")
rm -rf "$T"

echo "== catalogue generator, A and B with the source column -> bin/binGlobal_{A,B}_src"
T=$(mktemp -d)
cp -r "$HERE"/catalogue/src_A "$HERE"/catalogue/src_B "$T/"
(cd "$T" && patch -s -p0 < "$HERE/catalogue/sources_column.patch" \
    && $CXX $CAT_FLAGS -std=c++17 -pthread $EXTRA_FLAGS \
       src_A/main_CL_global.cpp src_A/functions.cpp src_A/basics.cpp -o "$B/binGlobal_A_src" \
    && $CXX $CAT_FLAGS -std=c++17 -pthread $EXTRA_FLAGS -Isrc_B -Isrc_A \
       src_A/main_CL_global.cpp src_B/functions.cpp src_A/basics.cpp -o "$B/binGlobal_B_src")
rm -rf "$T"

echo "== validation ensemble, A    -> bin/binValA"
(cd "$HERE/validation" && $CXX -O2 -std=c++17 -pthread $EXTRA_FLAGS \
    main_extended.cpp functions_scenarioA.cpp basics.cpp -o "$B/binValA")
echo "== validation ensemble, B    -> bin/binValB"
(cd "$HERE/validation" && $CXX -O2 -std=c++17 -pthread $EXTRA_FLAGS \
    main_extended.cpp functions_scenarioB.cpp basics.cpp -o "$B/binValB")
echo "done: $(ls "$B" | tr '\n' ' ')"
