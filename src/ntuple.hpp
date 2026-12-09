// ntuple.hpp - the n-tuple network: our model.
//
// The network is a set of score tables. Each table belongs to a "shape": a
// fixed group of cells (4 cells in the small network, 6 in the big one).
// A table holds one number (a "weight") for every combination of tiles those
// cells can contain: 16^4 = 65,536 weights for 4 cells, 16^6 = 16,777,216 for 6.
// All weights start at 0.
//
// Each shape is also used in its 8 rotations and reflections, all sharing the
// same table: a pattern is worth the same in any corner or edge. Every
// (shape, rotation/reflection) pair is one "lookup".
//
//   value(board)         = sum of the weights picked by all the lookups
//                        = the network's estimate of the points still to come
//   update(board, delta) = spread delta equally over those same weights, so
//                          value(board) moves by delta (exactly, when all the
//                          lookups pick different weights)
//
// Temporal coherence (TC) learning, optional (enable_tc()): every weight gets
// its own learning rate, worked out from its history of changes:
//   E = sum of its changes, A = sum of their sizes, rate = |E| / A (1 at first).
// Changes that keep the same sign (still learning) keep the rate near 1;
// changes that go up and down (settled, only noise) bring it toward 0.
// E and A triple the memory while training; they are saved in a
// separate file (<network>.tc) so training can be continued.
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "board.hpp"

namespace g2048 {

class NTupleNetwork {
public:
    using Shape = std::vector<int>;  // cell indices 0..15 (cell = 4*row + col)
    static constexpr int MAX_SHAPE_CELLS = 6;

    explicit NTupleNetwork(const std::vector<Shape>& shapes) {
        for (size_t t = 0; t < shapes.size(); ++t) {
            const Shape& s = shapes[t];
            if (s.empty() || s.size() > MAX_SHAPE_CELLS)
                throw std::invalid_argument("a shape needs 1 to 6 cells");
            for (int c : s)
                if (c < 0 || c > 15) throw std::invalid_argument("cells go from 0 to 15");
            shapes_.push_back(s);
            tables_.emplace_back(size_t{1} << (4 * s.size()), 0.0f);
            for (int sym = 0; sym < 8; ++sym) {
                Lookup l{};
                l.table = static_cast<int>(t);
                l.size = static_cast<int>(s.size());
                for (size_t j = 0; j < s.size(); ++j) l.cells[j] = transform(s[j], sym);
                lookups_.push_back(l);
            }
        }
    }

    // 5 shapes of 4 cells: outer row, inner row, corner square, edge square,
    // center square. With rotations/reflections they cover every row, column
    // and 2x2 square of the board. 40 lookups, ~1.3 MB.
    static NTupleNetwork small() {
        return NTupleNetwork({{0, 1, 2, 3}, {4, 5, 6, 7}, {0, 1, 4, 5}, {1, 2, 5, 6}, {5, 6, 9, 10}});
    }

    // The standard "4x6" network of the strong 2048 programs: two 6-cell
    // L-shapes (an edge row plus 2 cells) and two 2x3 blocks. 32 lookups, ~270 MB.
    static NTupleNetwork big() {
        return NTupleNetwork({{0, 1, 2, 3, 4, 5}, {4, 5, 6, 7, 8, 9}, {0, 1, 2, 4, 5, 6}, {4, 5, 6, 8, 9, 10}});
    }

    static NTupleNetwork by_name(const std::string& name) {
        if (name == "small") return small();
        if (name == "big") return big();
        throw std::invalid_argument("unknown network '" + name + "' (use small or big)");
    }

    float value(Board b) const {
        float v = 0.0f;
        for (const Lookup& l : lookups_) v += tables_[static_cast<size_t>(l.table)][index(b, l)];
        return v;
    }

    void update(Board b, float delta) {
        const float share = delta / static_cast<float>(lookups_.size());
        for (const Lookup& l : lookups_) tables_[static_cast<size_t>(l.table)][index(b, l)] += share;
    }

    bool tc_enabled() const { return !tc_e_.empty(); }

    void enable_tc() {
        if (tc_enabled()) return;
        for (const auto& t : tables_) {
            tc_e_.emplace_back(t.size(), 0.0f);
            tc_a_.emplace_back(t.size(), 0.0f);
        }
    }

    // Like update(), but each weight moves by (its own rate) x (its share of delta).
    void update_tc(Board b, float delta) {
        const float share = delta / static_cast<float>(lookups_.size());
        const float size = std::fabs(share);
        for (const Lookup& l : lookups_) {
            const size_t t = static_cast<size_t>(l.table), i = index(b, l);
            float& e = tc_e_[t][i];
            float& a = tc_a_[t][i];
            const float rate = a > 0.0f ? std::fabs(e) / a : 1.0f;
            tables_[t][i] += rate * share;
            e += share;
            a += size;
        }
    }

    // The TC history (E and A of every weight), for continuing a training run.
    void save_tc(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot write " + path);
        f.write(TC_MAGIC, 8);
        for (const auto* arrays : {&tc_e_, &tc_a_})
            for (const auto& t : *arrays)
                f.write(reinterpret_cast<const char*>(t.data()), static_cast<std::streamsize>(t.size() * sizeof(float)));
        if (!f) throw std::runtime_error("error while writing " + path);
    }

    void load_tc(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path);
        char magic[8];
        f.read(magic, 8);
        if (!f || std::memcmp(magic, TC_MAGIC, 8) != 0) throw std::runtime_error(path + " is not a TC file");
        enable_tc();
        for (auto* arrays : {&tc_e_, &tc_a_})
            for (auto& t : *arrays)
                f.read(reinterpret_cast<char*>(t.data()), static_cast<std::streamsize>(t.size() * sizeof(float)));
        if (!f || f.peek() != std::char_traits<char>::eof())
            throw std::runtime_error(path + ": file size does not match the network");
    }

    size_t num_tables() const { return tables_.size(); }
    size_t num_lookups() const { return lookups_.size(); }
    size_t num_weights() const {
        size_t n = 0;
        for (const auto& t : tables_) n += t.size();
        return n;
    }
    const std::vector<Shape>& shapes() const { return shapes_; }

    // File format: "NT2048v1", number of shapes, each shape's cells, then every
    // table's weights as 32-bit floats. The shapes are stored so a file always
    // loads into the right network.
    void save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot write " + path);
        f.write(MAGIC, 8);
        write_u32(f, static_cast<uint32_t>(shapes_.size()));
        for (const Shape& s : shapes_) {
            write_u32(f, static_cast<uint32_t>(s.size()));
            for (int c : s) write_u32(f, static_cast<uint32_t>(c));
        }
        for (const auto& t : tables_)
            f.write(reinterpret_cast<const char*>(t.data()), static_cast<std::streamsize>(t.size() * sizeof(float)));
        if (!f) throw std::runtime_error("error while writing " + path);
    }

    static NTupleNetwork load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path);
        char magic[8];
        f.read(magic, 8);
        if (!f || std::memcmp(magic, MAGIC, 8) != 0) throw std::runtime_error(path + " is not a network file");
        const uint32_t n = read_u32(f);
        if (n == 0 || n > 64) throw std::runtime_error(path + ": bad number of shapes");
        std::vector<Shape> shapes(n);
        for (Shape& s : shapes) {
            const uint32_t k = read_u32(f);
            if (k == 0 || k > MAX_SHAPE_CELLS) throw std::runtime_error(path + ": bad shape size");
            for (uint32_t j = 0; j < k; ++j) s.push_back(static_cast<int>(read_u32(f)));
        }
        NTupleNetwork net(shapes);
        for (auto& t : net.tables_)
            f.read(reinterpret_cast<char*>(t.data()), static_cast<std::streamsize>(t.size() * sizeof(float)));
        if (!f || f.peek() != std::char_traits<char>::eof())
            throw std::runtime_error(path + ": file size does not match its shapes");
        return net;
    }

private:
    struct Lookup {
        int table;
        int size;
        std::array<int, MAX_SHAPE_CELLS> cells;
    };

    static constexpr char MAGIC[9] = "NT2048v1";
    static constexpr char TC_MAGIC[9] = "NT2048tc";

    // Where cell `cell` goes under symmetry `sym` (0..7): mirror left-right if
    // bit 2 is set, then rotate 90 degrees clockwise (sym & 3) times.
    static int transform(int cell, int sym) {
        int r = cell / 4, c = cell % 4;
        if (sym & 4) c = 3 - c;
        for (int k = 0; k < (sym & 3); ++k) {
            const int nr = c, nc = 3 - r;
            r = nr;
            c = nc;
        }
        return 4 * r + c;
    }

    // The table position for this lookup: the exponents of its cells, 4 bits each.
    static size_t index(Board b, const Lookup& l) {
        size_t idx = 0;
        for (int j = 0; j < l.size; ++j)
            idx |= static_cast<size_t>(get_cell(b, l.cells[static_cast<size_t>(j)])) << (4 * j);
        return idx;
    }

    static void write_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
    static uint32_t read_u32(std::ifstream& f) {
        uint32_t v = 0;
        f.read(reinterpret_cast<char*>(&v), 4);
        if (!f) throw std::runtime_error("unexpected end of network file");
        return v;
    }

    std::vector<Shape> shapes_;
    std::vector<std::vector<float>> tables_;
    std::vector<std::vector<float>> tc_e_, tc_a_;  // TC history; empty when TC is off
    std::vector<Lookup> lookups_;
};

}  // namespace g2048
