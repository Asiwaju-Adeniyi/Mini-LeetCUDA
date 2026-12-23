// ArithTuple playground: what a TMA coordinate tensor holds, and what happens at the edge.
// Host only: no kernel, no GPU.  Build and run with ./run.sh arith_tuple.cu
//
// Change M, N, TM, TN and re-run. When TM/TN don't divide M/N, edge tiles go out of bounds.

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cute/tensor.hpp>

using namespace cute;

constexpr int M  = 8, N  = 8;   // global matrix
constexpr int TM = 3, TN = 3;   // tile

int main() {
    // Pad the buffer past M*N with 999, so an out-of-bounds pointer read is visible (and safe).
    std::vector<int> buf(M * N + (TM + 1) * (N + TN), 999);
    srand(0);
    for (int i = 0; i < M * N; ++i) buf[i] = 10 + rand() % 90;

    // 1. Data tensor: the engine is a pointer, the strides are ints.
    auto A = make_tensor(buf.data(), make_layout(make_shape(M, N), LayoutRight{}));
    printf("\n[1] A, the data\n");
    print_tensor(A);

    // 2. Coordinate tensor: the engine is an ArithTuple, the strides are basis vectors.
    //    This is what tma.get_tma_tensor(shape(A)) returns for a row-major A.
    //    E<1>, E<0>: TMA wants the contiguous dimension (the column) first, so it holds (n, m).
    auto C = make_coord_tensor(make_layout(make_shape(M, N), make_stride(E<1>{}, E<0>{})));
    printf("\n[2] C, the TMA coordinates (n,m)\n");
    print_tensor(C);

    // 3. Tile both in the same way, and compare each tile.
    int tilesM = ceil_div(M, TM), tilesN = ceil_div(N, TN);
    printf("\n[3] %d x %d tiles (ceil_div). M/TM x N/TN would launch only %d x %d\n",
           tilesM, tilesN, M / TM, N / TN);

    for (int i = 0; i < tilesM; ++i) {
        for (int j = 0; j < tilesN; ++j) {
            auto a = local_tile(A, Tile<Int<TM>, Int<TN>>{}, make_coord(i, j));
            auto c = local_tile(C, Tile<Int<TM>, Int<TN>>{}, make_coord(i, j));

            printf("\ntile (%d,%d)  starts at ", i, j);
            print(c.data());
            printf("\n   %-*s%-*s%s\n", TN * 7 + 3, "coords (n,m)", TN * 5 + 3, "raw pointer", "TMA load");

            for (int m = 0; m < TM; ++m) {
                printf("   ");
                for (int n = 0; n < TN; ++n) {
                    auto x = c(m, n);
                    bool oob = get<0>(x) >= N || get<1>(x) >= M;
                    printf("(%d,%d)%c ", int(get<0>(x)), int(get<1>(x)), oob ? '*' : ' ');
                }
                printf("   ");
                for (int n = 0; n < TN; ++n) printf("%4d ", a(m, n));
                printf("   ");
                // Models the hardware rule: an out-of-bounds element is loaded as 0.
                for (int n = 0; n < TN; ++n) {
                    auto x = c(m, n);
                    bool oob = get<0>(x) >= N || get<1>(x) >= M;
                    printf("%4d ", oob ? 0 : A(int(get<1>(x)), int(get<0>(x))));
                }
                printf("\n");
            }
        }
    }
    printf("\n* = out of bounds\n");
}
