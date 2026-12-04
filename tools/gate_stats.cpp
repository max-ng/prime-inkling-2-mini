// Collect the statistics for a fixed-gate fit from the original Inkling 2 Mini.
//
// The model runs with its per-token gate controllers. At every merge site the tool reads the
// current pass x, the message m and the controller output y, and sums x*x, m*m, x*m, x*y, m*y
// and y*y per channel in float64, over the completion tokens of each row.
//
//   gate_stats -m Inkling-2-Mini-IQ4_NL.gguf -i calibration.jsonl -o stats
//
// writes stats.bin (float64, [site][6][channel]) and stats.json. tools/fit_gates.py solves the gates.
// Each line of the input is one of:
//   {"prompt": "<chat-formatted text>", "completion": "<the model's reply, thinking included>"}
//   {"ids": [token ids], "skip": n}   the first n tokens are context and are not counted
// Needs llama.cpp with the fixed-gate change (branch prime-inkling).

#include "llama.h"
#include "ggml-backend.h"
#include "nlohmann/json.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using json = nlohmann::json;

static const char * PREFIX = "inkling_gate_stats-";
static const int N_MOMENTS = 6;

struct site_sums {
    std::vector<double> sums; // [6][n_embd]
    uint64_t tokens = 0;
};

struct stats_state {
    int64_t n_embd = 0;
    int pos0 = 0;   // position of the first token of the current batch
    int n_skip = 0; // tokens before this position are not counted
    int seen = 0;   // sites seen in the current batch
    std::map<std::tuple<int, int, int>, site_sums> sites;
    std::vector<float> buf;
};

static bool collect(ggml_tensor * t, bool ask, void * user_data) {
    if (strncmp(t->name, PREFIX, strlen(PREFIX)) != 0) {
        return !ask;
    }
    if (ask) {
        return true;
    }
    auto & st = *static_cast<stats_state *>(user_data);
    int pass = 0, layer = 0, ctrl = 0;
    if (sscanf(t->name + strlen(PREFIX), "%d-%d-%d", &pass, &layer, &ctrl) != 3) {
        throw std::runtime_error(std::string("bad stats tensor name: ") + t->name);
    }
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[1] % 3 != 0) {
        throw std::runtime_error("expected a contiguous float32 stats tensor [n_embd, 3*n_tokens]");
    }
    const int64_t n = t->ne[0];
    const int64_t n_tok = t->ne[1] / 3;
    if (st.n_embd == 0) {
        st.n_embd = n;
    }
    st.buf.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, st.buf.data(), 0, ggml_nbytes(t));

    auto & s = st.sites[{pass, layer, ctrl}];
    s.sums.resize(N_MOMENTS * n, 0.0);
    double * xx = s.sums.data();
    double * mm = xx + n;
    double * xm = mm + n;
    double * xy = xm + n;
    double * my = xy + n;
    double * yy = my + n;
    for (int64_t i = 0; i < n_tok; ++i) {
        if (st.pos0 + i < st.n_skip) {
            continue;
        }
        const float * x = st.buf.data() + i * n;
        const float * m = st.buf.data() + (n_tok + i) * n;
        const float * y = st.buf.data() + (2 * n_tok + i) * n;
        for (int64_t c = 0; c < n; ++c) {
            const double xc = x[c], mc = m[c], yc = y[c];
            xx[c] += xc * xc;
            mm[c] += mc * mc;
            xm[c] += xc * mc;
            xy[c] += xc * yc;
            my[c] += mc * yc;
            yy[c] += yc * yc;
        }
        ++s.tokens;
    }
    ++st.seen;
    return true;
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    int n = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, false, true);
    std::vector<llama_token> out(n);
    if (llama_tokenize(vocab, text.data(), text.size(), out.data(), n, false, true) != n) {
        throw std::runtime_error("tokenization failed");
    }
    return out;
}

static void usage(const char * argv0) {
    fprintf(stderr, "usage: %s -m model.gguf -i rows.jsonl -o out_prefix [-ngl 99] [-b 512]\n", argv0);
    exit(1);
}

int main(int argc, char ** argv) {
    std::string model_path, input_path, out_prefix;
    int ngl = 99, n_batch = 512;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (i + 1 >= argc) {
            usage(argv[0]);
        }
        if (a == "-m") {
            model_path = argv[++i];
        } else if (a == "-i") {
            input_path = argv[++i];
        } else if (a == "-o") {
            out_prefix = argv[++i];
        } else if (a == "-ngl") {
            ngl = atoi(argv[++i]);
        } else if (a == "-b") {
            n_batch = atoi(argv[++i]);
        } else {
            usage(argv[0]);
        }
    }
    if (model_path.empty() || input_path.empty() || out_prefix.empty()) {
        usage(argv[0]);
    }

    // the graph adds the stats nodes only when this is set
    setenv("LLAMA_INKLING_GATE_STATS", "1", 1);

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "cannot load %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    struct row {
        std::vector<llama_token> ids;
        int skip;
    };
    std::vector<row> rows;
    size_t n_max = 0;
    {
        std::ifstream in(input_path);
        std::string line;
        while (std::getline(in, line)) {
            if (line.find_first_not_of(" \t\r") == std::string::npos) {
                continue;
            }
            json j = json::parse(line);
            row r;
            if (j.contains("ids")) {
                r.ids = j.at("ids").get<std::vector<llama_token>>();
                r.skip = j.value("skip", 0);
            } else {
                r.ids = tokenize(vocab, j.at("prompt").get<std::string>());
                r.skip = (int) r.ids.size();
                const auto completion = tokenize(vocab, j.at("completion").get<std::string>());
                r.ids.insert(r.ids.end(), completion.begin(), completion.end());
            }
            if (r.skip < 0 || r.skip >= (int) r.ids.size()) {
                throw std::runtime_error("a row has no tokens to count");
            }
            n_max = std::max(n_max, r.ids.size());
            rows.push_back(std::move(r));
        }
    }
    if (rows.empty()) {
        fprintf(stderr, "no rows in %s\n", input_path.c_str());
        return 1;
    }

    stats_state st;
    auto cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) ((n_max + 255) / 256 * 256);
    cparams.n_batch = n_batch;
    cparams.n_ubatch = n_batch;
    cparams.cb_eval = collect;
    cparams.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "cannot create a context of %u tokens\n", cparams.n_ctx);
        return 1;
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    int expected = -1;
    uint64_t counted = 0;
    for (size_t r = 0; r < rows.size(); ++r) {
        llama_memory_clear(llama_get_memory(ctx), true);
        const auto & ids = rows[r].ids;
        st.n_skip = rows[r].skip;
        for (int pos = 0; pos < (int) ids.size(); pos += n_batch) {
            const int n = std::min<int>(n_batch, ids.size() - pos);
            llama_batch_ext_clear(batch);
            for (int i = 0; i < n; ++i) {
                const llama_pos p = pos + i;
                const int32_t idx = llama_batch_ext_add_token(batch, 0, ids[pos + i]);
                if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &p)) {
                    fprintf(stderr, "cannot add token %d of row %zu to the batch\n", p, r);
                    return 1;
                }
            }
            st.pos0 = pos;
            st.seen = 0;
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                fprintf(stderr, "decode failed at row %zu\n", r);
                return 1;
            }
            if (expected < 0) {
                expected = st.seen;
            }
            if (st.seen == 0 || st.seen != expected) {
                fprintf(stderr, "found %d gate sites in a batch, expected %d. Use the original model (with gate controllers) and a build with the fixed-gate change.\n", st.seen, expected);
                return 1;
            }
        }
        counted += ids.size() - rows[r].skip;
        fprintf(stderr, "\rrow %zu/%zu, %llu tokens counted", r + 1, rows.size(), (unsigned long long) counted);
    }
    fprintf(stderr, "\n");

    json sites = json::array();
    {
        std::ofstream out(out_prefix + ".bin", std::ios::binary);
        for (const auto & [key, s] : st.sites) {
            if (s.tokens != counted) {
                throw std::runtime_error("a gate site missed tokens");
            }
            out.write(reinterpret_cast<const char *>(s.sums.data()), s.sums.size() * sizeof(double));
            sites.push_back({std::get<0>(key), std::get<1>(key), std::get<2>(key)});
        }
    }
    json meta = {
        {"model", model_path.substr(model_path.find_last_of("/\\") + 1)},
        {"rows", rows.size()},
        {"tokens", counted},
        {"n_embd", st.n_embd},
        {"moments", {"xx", "mm", "xm", "xy", "my", "yy"}},
        {"sites", sites},
        {"site_axes", {"looped pass (0 = second pass)", "physical layer", "site (0 Q, 1 K, 2 V, 3 MoE)"}},
        {"layout", "float64 little-endian, [site][moment][channel]"},
    };
    std::ofstream(out_prefix + ".json") << meta.dump(2) << "\n";
    fprintf(stderr, "wrote %s.bin and %s.json: %zu sites, %llu tokens\n", out_prefix.c_str(), out_prefix.c_str(), st.sites.size(), (unsigned long long) counted);

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
