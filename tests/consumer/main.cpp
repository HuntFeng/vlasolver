#include <grid.hpp>

int main() {
    Grid grid({8, 9, 4, 6}, 3, {0, 0}, {1, 1});
    return grid.dx == 0.125 ? 0 : 1;
}
