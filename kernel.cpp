#include <cmath>
#include <chrono>
#include <cstdint>
#include <limits>
#include <cfenv>

struct Node { int left, right, feature; float value; int missing_left; };
static_assert(sizeof(Node)==20 && std::numeric_limits<float>::is_iec559);
using Index = std::uint64_t;
using Predict = int (*)(void*, const char*, const char*, void*, const Index**,
                        Index*, const float**);
struct Model {
    const Node* nodes;
    const int* roots;
    const int* features;
    const float* cuts;
    const float* table;
    void* booster;
    Predict predict;
    int trees, width, stride;
};

int region(const Model& m, const float* row) {
    int key = 0;
    for (int j=0; j<2; ++j) {
        float x = row[m.features[j]];
        if (std::isnan(x)) return 0;
        auto c = m.cuts + j*3;
        key = key*4 + (x>=c[0]) + (x>=c[1]) + (x>=c[2]);
    }
    return key+1;
}

inline float leaf(const Model& m, int t, const float* row) {
    int i = m.roots[t];
    while (m.nodes[i].left != -1) {
        const Node& n = m.nodes[i];
        float x = row[n.feature];
        bool left = std::isnan(x) ? n.missing_left : x < n.value;
        i = left ? n.left : n.right;
    }
    return m.nodes[i].value;
}

template<bool Check, bool Grid, bool Audit>
void traverse(const Model& m, const float* x, int n, unsigned char* labels,
              float* margins, int* used) {
    for (int r=0; r<n; ++r) {
        auto row = x + r*m.width;
        float sum = 0;
        int t = 0;
        if constexpr (Check) {
            int key = Grid ? region(m, row) : 0;
            auto tab = m.table + key*2*(m.trees+1);
            // The caller guarantees a positive stride dividing the tree count.
            while (t < m.trees) {
                int end = t + m.stride;
                for (; t<end; ++t) sum += leaf(m, t, row);
                if (sum >= tab[2*t]) { labels[r]=1; break; }
                if (sum <= tab[2*t+1]) { labels[r]=0; break; }
            }
        } else {
            for (; t<m.trees; ++t) sum += leaf(m, t, row);
            labels[r] = sum > 0;
        }
        if constexpr (Audit) { used[r] = t; margins[r] = sum; }
    }
}

template<bool Audit>
int evaluate(const Model& m, const float* x, int n, const char* array,
             unsigned char* labels, float* margins, int* used) {
    if (m.stride == -1) {
        const Index* shape = nullptr;
        Index dim = 0;
        const float* out = nullptr;
        const char* cfg = R"({"type":1,"training":false,"iteration_begin":0,"iteration_end":0,"missing":NaN,"strict_shape":false,"cache_id":0})";
        if (m.predict(m.booster,array,cfg,nullptr,&shape,&dim,&out) ||
            dim!=1 || shape[0]!=Index(n)) return -1;
        for (int i=0; i<n; ++i) {
            labels[i] = out[i]>0;
            if constexpr(Audit) { margins[i]=out[i]; used[i]=m.trees; }
        }
    } else if (m.stride == 0)
        traverse<false,false,Audit>(m,x,n,labels,margins,used);
    else if (m.stride > 0 && m.trees % m.stride == 0) {
        if (m.cuts) traverse<true,true,Audit>(m,x,n,labels,margins,used);
        else traverse<true,false,Audit>(m,x,n,labels,margins,used);
    } else return -1;
    return 0;
}

extern "C" long long score(const Model* m, const float* x, int n, const char* array,
                           unsigned char* labels, float* margins, int* used) {
    using Clock = std::chrono::steady_clock;
    if (margins) return evaluate<true>(*m,x,n,array,labels,margins,used);
    auto start = Clock::now();
    int rc = evaluate<false>(*m,x,n,array,labels,nullptr,nullptr);
    auto elapsed = Clock::now()-start;
    return rc ? -1 : std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
}

extern "C" int ieee_mode() {
    volatile float s = std::numeric_limits<float>::denorm_min();
    return std::fegetround()==FE_TONEAREST && s+s > s;
}
