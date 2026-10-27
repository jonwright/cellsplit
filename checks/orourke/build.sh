#!/bin/sh
# Build O'Rourke's convconv ("Computational Geometry in C", 2nd ed., Ch. 7)
# for use as ground truth in the checks.
#
#   ./build.sh [path/to/Ccode2.tar.gz]
#
# The code is not vendored here: its notice allows redistribution only in its
# entirety. Without an argument it is downloaded from the author's page:
#   https://www.science.smith.edu/~jorourke/books/ftp.html
# into checks/orourke/build/ (gitignored).
#
# One local change: convconv prints intersection points with "%8.2lf"; these
# are changed to "%.17g" so the points keep full double precision. The
# algorithm is untouched.
set -e
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$here/build"
if [ -n "$1" ]; then
    cp "$1" "$here/build/Ccode2.tar.gz"
fi
cd "$here/build"
URL=https://www.science.smith.edu/~jorourke/CGCode/SecondEdition/Ccode2.tar.gz
[ -f Ccode2.tar.gz ] || curl -sSf -o Ccode2.tar.gz "$URL"
rm -rf convconv && tar xzf Ccode2.tar.gz convconv
sed -i 's/%8\.2lf/%.17g/g' convconv/convconv.c
cc -O1 -w -o convconv/convconv convconv/convconv.c -lm
echo "built $(pwd)/convconv/convconv"
