// What WGSL has and CUDA C++ lacks. `translate.rs` writes the program behind this.
#define FN __device__ __forceinline__
#define EACH(n) for (unsigned i = 0; i < n; i++)
typedef unsigned u32;

template <class T, unsigned N> struct vec {
    T v[N];
    FN T& operator[](u32 i) { return v[i]; }
    FN const T& operator[](u32 i) const { return v[i]; }
};
template <class T> struct alignas(4 * sizeof(T)) vec<T, 4> {
    T v[4];
    FN T& operator[](u32 i) { return v[i]; }
    FN const T& operator[](u32 i) const { return v[i]; }
};
template <class T, unsigned N> struct arr {
    T v[N];
    FN T& operator[](u32 i) { return v[i]; }
    FN const T& operator[](u32 i) const { return v[i]; }
};
template <unsigned C, unsigned R> struct mat { // Columns, as in WGSL.
    vec<float, R> v[C];
    FN vec<float, R>& operator[](u32 i) { return v[i]; }
    FN const vec<float, R>& operator[](u32 i) const { return v[i]; }
};

#define BINARY(op) \
    template <class T, unsigned N> FN auto operator op(const vec<T, N>& a, const vec<T, N>& b) { \
        vec<decltype(a[0] op b[0]), N> r; EACH(N) r[i] = a[i] op b[i]; return r; } \
    template <class T, unsigned N> FN auto operator op(const vec<T, N>& a, T b) { \
        vec<decltype(a[0] op b), N> r; EACH(N) r[i] = a[i] op b; return r; } \
    template <class T, unsigned N> FN auto operator op(T a, const vec<T, N>& b) { \
        vec<decltype(a op b[0]), N> r; EACH(N) r[i] = a op b[i]; return r; }
BINARY(+) BINARY(-) BINARY(*) BINARY(/) BINARY(%) BINARY(<<) BINARY(>>)
BINARY(==) BINARY(!=) BINARY(<) BINARY(<=) BINARY(>) BINARY(>=)
#define BITS(op) \
    template <class T, unsigned N> FN vec<T, N> operator op(const vec<T, N>& a, const vec<T, N>& b) { \
        vec<T, N> r; EACH(N) r[i] = (T)(a[i] op b[i]); return r; }
BITS(&) BITS(|) BITS(^)
template <class T, unsigned N> FN vec<T, N> operator-(const vec<T, N>& a) { vec<T, N> r; EACH(N) r[i] = -a[i]; return r; }
template <class T, unsigned N> FN vec<T, N> operator~(const vec<T, N>& a) { vec<T, N> r; EACH(N) r[i] = ~a[i]; return r; }
template <unsigned N> FN vec<bool, N> operator!(const vec<bool, N>& a) { vec<bool, N> r; EACH(N) r[i] = !a[i]; return r; }

template <unsigned N, class T> FN vec<T, N> splat(T x) { vec<T, N> r; EACH(N) r[i] = x; return r; }
template <class T> FN T select_(bool c, const T& yes, const T& no) { return c ? yes : no; }
template <class T, unsigned N> FN vec<T, N> select_(const vec<bool, N>& c, const vec<T, N>& yes, const vec<T, N>& no) {
    vec<T, N> r; EACH(N) r[i] = c[i] ? yes[i] : no[i]; return r;
}
template <class T, class F> FN T cast(F x) { return (T)x; }
template <class T, class F, unsigned N> FN vec<T, N> cast(const vec<F, N>& x) { vec<T, N> r; EACH(N) r[i] = (T)x[i]; return r; }
template <class T, class F> FN T bits(const F& x) { union U { F f; T t; FN U() {} } u; u.f = x; return u.t; }
template <unsigned N> FN bool all_(const vec<bool, N>& a) { bool r = true; EACH(N) r = r && a[i]; return r; }
template <unsigned N> FN bool any_(const vec<bool, N>& a) { bool r = false; EACH(N) r = r || a[i]; return r; }

#define ONE(name, call) \
    FN float name##_(float x) { return call; } \
    template <unsigned N> FN vec<float, N> name##_(const vec<float, N>& a) { vec<float, N> r; EACH(N) r[i] = name##_(a[i]); return r; }
ONE(cos, cosf(x)) ONE(sin, sinf(x)) ONE(tan, tanf(x)) ONE(tanh, tanhf(x)) ONE(exp, expf(x)) ONE(log, logf(x))
ONE(sqrt, sqrtf(x)) ONE(inverseSqrt, 1.0f / sqrtf(x)) ONE(ceil, ceilf(x)) ONE(floor, floorf(x)) ONE(trunc, truncf(x))
ONE(round, rintf(x)) ONE(fract, x - floorf(x)) ONE(acos, acosf(x)) ONE(asin, asinf(x)) ONE(atan, atanf(x))
#define MANY(name, args, pass, call) \
    template <class T> FN T name##_ args(T) { return call; } \
    template <class T, unsigned N> FN vec<T, N> name##_ args(vec<T COMMA N>) { vec<T, N> r; EACH(N) r[i] = name##_ pass; return r; }
#define COMMA ,
#define A1(T) (T a)
#define A2(T) (T a, T b)
#define A3(T) (T a, T b, T c)
MANY(abs, A1, (a[i]), a < T(0) ? -a : a)
MANY(sign, A1, (a[i]), T((a > T(0)) - (a < T(0))))
MANY(min, A2, (a[i], b[i]), b < a ? b : a)
MANY(max, A2, (a[i], b[i]), a < b ? b : a)
MANY(clamp, A3, (a[i], b[i], c[i]), min_(max_(a, b), c))
MANY(mix, A3, (a[i], b[i], c[i]), a * (T(1) - c) + b * c)
MANY(fma, A3, (a[i], b[i], c[i]), a * b + c)
template <class T, unsigned N> FN vec<T, N> mix_(vec<T, N> a, vec<T, N> b, T c) { return a * (T(1) - c) + b * c; }
FN float abs_(float x) { return fabsf(x); }
FN u32 abs_(u32 x) { return x; }
FN float pow_(float a, float b) { return powf(a, b); }
FN float atan2_(float y, float x) { return atan2f(y, x); }

template <class T, unsigned N> FN T dot_(const vec<T, N>& a, const vec<T, N>& b) {
    T r = a[0] * b[0]; for (unsigned i = 1; i < N; i++) r += a[i] * b[i]; return r;
}
template <class T> FN vec<T, 3> cross_(const vec<T, 3>& a, const vec<T, 3>& b) {
    return {{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}};
}
template <unsigned N> FN float length_(const vec<float, N>& a) { return sqrtf(dot_(a, a)); }
template <unsigned N> FN vec<float, N> normalize_(const vec<float, N>& a) { return a * (1.0f / length_(a)); }

template <unsigned C, unsigned R> FN mat<C, R> operator+(const mat<C, R>& a, const mat<C, R>& b) { mat<C, R> r; EACH(C) r[i] = a[i] + b[i]; return r; }
template <unsigned C, unsigned R> FN mat<C, R> operator-(const mat<C, R>& a, const mat<C, R>& b) { mat<C, R> r; EACH(C) r[i] = a[i] - b[i]; return r; }
template <unsigned C, unsigned R> FN mat<C, R> operator*(const mat<C, R>& a, float b) { mat<C, R> r; EACH(C) r[i] = a[i] * b; return r; }
template <unsigned C, unsigned R> FN mat<C, R> operator*(float a, const mat<C, R>& b) { return b * a; }
template <unsigned C, unsigned R> FN vec<float, R> operator*(const mat<C, R>& m, const vec<float, C>& x) {
    vec<float, R> r = m[0] * x[0]; for (unsigned i = 1; i < C; i++) r = r + m[i] * x[i]; return r;
}
template <unsigned C, unsigned R> FN vec<float, C> operator*(const vec<float, R>& x, const mat<C, R>& m) {
    vec<float, C> r; EACH(C) r[i] = dot_(x, m[i]); return r;
}
template <unsigned K, unsigned C, unsigned R> FN mat<C, R> operator*(const mat<K, R>& a, const mat<C, K>& b) {
    mat<C, R> r; EACH(C) r[i] = a * b[i]; return r;
}
template <unsigned C, unsigned R> FN mat<R, C> transpose_(const mat<C, R>& m) {
    mat<R, C> r; EACH(R) for (unsigned k = 0; k < C; k++) r[i][k] = m[k][i]; return r;
}
