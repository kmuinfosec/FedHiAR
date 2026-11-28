/* FedHiAR entropy coder: adaptive binary arithmetic coding of the ternary symbols {0, +, -} of each message,
 * with a symbol-history context of depth L chosen per layer (L = 0 ... Lmax) and persistent integer counts.
 *
 * Per client and layer, for every depth L the coder keeps
 *   counts  n[c][s], c = the last L symbols of the client at the coordinate (3^L contexts), s in {0, 1, 2};
 *           unsigned integers with S fractional bits, initial value 1 (= 1 << S)
 *   history the client's previous symbols at every coordinate (newest symbol = the most significant base-3 digit)
 * One message (one client, one round):
 *   for every layer, in order:
 *     1. the encoder computes, for every depth L, the ideal code length of the layer's symbols under the depth-L
 *        counts (counts updated symbol by symbol inside the layer, as when coding), and picks the shortest L
 *     2. L is coded with a uniform distribution over 16 values (4 bits)
 *     3. the symbols are coded with the depth-L model, the counts growing by one per symbol
 *     4. every depth (also the ones not chosen) adds the layer's symbols to its counts and history; then all counts
 *        of the layer decay once: n <- n - (n >> 4) + (this message's increments)
 *   one termination of the arithmetic code, padded to whole bytes
 * Size of a message = padded bits + 16 bits per layer (the FP16 magnitude mu of the layer, sent alongside).
 * The decoder runs the same models; coder_message() decodes every message right after encoding it and returns the
 * number of mismatching symbols (0 when encoder and decoder agree).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define TOP  0xFFFFFFFFull
#define HALF 0x80000000ull
#define Q1   0x40000000ull
#define Q3   0xC0000000ull
#define MAXT (1ull << 30)
#define NDMAX 16

/* ---- arithmetic coder (32-bit integer, bit-oriented) ------------------------------------------------------------ */
typedef struct { uint64_t low, high; int64_t pending, nbits; uint8_t *buf; int64_t cap; } Enc;
typedef struct { uint64_t low, high, val; int64_t pos, nbits; const uint8_t *buf; } Dec;

static void put(Enc *e, int b) {
    if (e->nbits < e->cap * 8 && b) e->buf[e->nbits >> 3] |= (uint8_t)(0x80 >> (e->nbits & 7));
    e->nbits++;
}
static void out_pending(Enc *e, int b) { put(e, b); for (; e->pending; e->pending--) put(e, !b); }
static void enc_sym(Enc *e, uint64_t lo, uint64_t hi, uint64_t tot) {
    uint64_t r = e->high - e->low + 1;
    e->high = e->low + r * hi / tot - 1;
    e->low  = e->low + r * lo / tot;
    for (;;) {
        if (e->high < HALF) out_pending(e, 0);
        else if (e->low >= HALF) { out_pending(e, 1); e->low -= HALF; e->high -= HALF; }
        else if (e->low >= Q1 && e->high < Q3) { e->pending++; e->low -= Q1; e->high -= Q1; }
        else break;
        e->low <<= 1; e->high = (e->high << 1) | 1;
    }
}
static void enc_finish(Enc *e) { e->pending++; out_pending(e, e->low >= Q1); }
static int getb(Dec *d) {
    int64_t p = d->pos++;
    return p < d->nbits ? (d->buf[p >> 3] >> (7 - (p & 7))) & 1 : 0;
}
static void dec_init(Dec *d, const uint8_t *buf, int64_t nbits) {
    d->buf = buf; d->nbits = nbits; d->pos = 0; d->low = 0; d->high = TOP; d->val = 0;
    for (int i = 0; i < 32; i++) d->val = (d->val << 1) | getb(d);
}
static void dec_renorm(Dec *d) {
    for (;;) {
        if (d->high < HALF) {}
        else if (d->low >= HALF) { d->low -= HALF; d->high -= HALF; d->val -= HALF; }
        else if (d->low >= Q1 && d->high < Q3) { d->low -= Q1; d->high -= Q1; d->val -= Q1; }
        else break;
        d->low <<= 1; d->high = (d->high << 1) | 1; d->val = (d->val << 1) | getb(d);
    }
}
static int dec_sym(Dec *d, const uint32_t *f, uint64_t tot) {
    uint64_t r = d->high - d->low + 1;
    uint64_t c = ((d->val - d->low + 1) * tot - 1) / r;
    int s = 0; uint64_t lo = 0;
    while (lo + f[s] <= c) { lo += f[s]; s++; }
    uint64_t hi = lo + f[s];
    d->high = d->low + r * hi / tot - 1;
    d->low  = d->low + r * lo / tot;
    dec_renorm(d);
    return s;
}
static int dec_uniform16(Dec *d) {
    uint64_t r = d->high - d->low + 1;
    int s = (int)(((d->val - d->low + 1) * 16 - 1) / r);
    d->high = d->low + r * (uint64_t)(s + 1) / 16 - 1;
    d->low  = d->low + r * (uint64_t)s / 16;
    dec_renorm(d);
    return s;
}

/* ---- context model of one depth L for all clients and layers ---------------------------------------------------- */
typedef struct { uint32_t *tab, *inc; uint16_t *hist; int64_t *hoff; int nctx, T; uint32_t one; } Model;

static void model_init(Model *m, int nclients, int T, const int32_t *tsize, int L, int S) {
    m->nctx = 1; for (int i = 0; i < L; i++) m->nctx *= 3;
    m->T = T; m->one = 1u << S;
    int64_t nt = (int64_t)nclients * T * m->nctx * 3;
    m->tab = malloc(nt * sizeof(uint32_t));
    for (int64_t i = 0; i < nt; i++) m->tab[i] = m->one;            /* initial count 1 */
    m->inc = calloc((size_t)m->nctx * 3, sizeof(uint32_t));
    m->hoff = malloc(((int64_t)nclients * T + 1) * sizeof(int64_t));
    int64_t o = 0;
    for (int c = 0; c < nclients; c++) for (int t = 0; t < T; t++) { m->hoff[c * T + t] = o; o += tsize[t]; }
    m->hoff[(int64_t)nclients * T] = o;
    m->hist = calloc(o, sizeof(uint16_t));                          /* histories start at the zero symbol */
}
static void model_free(Model *m) { free(m->tab); free(m->inc); free(m->hist); free(m->hoff); }

static uint32_t *table(Model *m, int c, int t) { return m->tab + ((int64_t)c * m->T + t) * m->nctx * 3; }
static uint16_t *history(Model *m, int c, int t) { return m->hist + m->hoff[(int64_t)c * m->T + t]; }

/* the three frequencies of context x; halves the counts if their total would overflow (never seen in practice) */
static uint64_t freqs(Model *m, uint32_t *tab, uint32_t x, uint32_t *f) {
    uint64_t tot = 0;
    for (int s = 0; s < 3; s++) { f[s] = tab[x * 3 + s] + m->inc[x * 3 + s]; tot += f[s]; }
    if (tot >= MAXT) {
        for (int s = 0; s < 3; s++) { tab[x * 3 + s] = (tab[x * 3 + s] >> 1) | 1; m->inc[x * 3 + s] >>= 1; }
        tot = 0;
        for (int s = 0; s < 3; s++) { f[s] = tab[x * 3 + s] + m->inc[x * 3 + s]; tot += f[s]; }
    }
    return tot;
}
static void push(Model *m, uint16_t *h, int j, int s) {          /* newest symbol becomes the top base-3 digit */
    uint32_t hi = (uint32_t)(m->nctx / 3);
    h[j] = (uint16_t)(hi ? s * hi + h[j] / 3 : 0);
}
static void decay(Model *m, uint32_t *tab) {                      /* n <- n - (n >> 4) + increments of this message */
    for (int i = 0; i < m->nctx * 3; i++) { tab[i] = tab[i] - (tab[i] >> 4) + m->inc[i]; m->inc[i] = 0; }
}

/* ideal code length of one layer under model m, without changing m */
static double dry(Model *m, int c, int t, int n, const uint8_t *sym) {
    uint32_t *tab = table(m, c, t); uint16_t *h = history(m, c, t);
    double cost = 0; uint32_t f[3];
    for (int j = 0; j < n; j++) {
        uint64_t tot = 0;
        for (int s = 0; s < 3; s++) { f[s] = tab[h[j] * 3 + s] + m->inc[h[j] * 3 + s]; tot += f[s]; }
        cost -= log2((double)f[sym[j]] / (double)tot);
        m->inc[h[j] * 3 + sym[j]] += m->one;
    }
    for (int j = 0; j < n; j++) m->inc[h[j] * 3 + sym[j]] = 0;     /* undo */
    return cost;
}
/* code (e != NULL), decode (d != NULL, writes out) or only update (both NULL) one layer with model m */
static int64_t layer(Model *m, int c, int t, int n, const uint8_t *sym, Enc *e, Dec *d, uint8_t *out) {
    uint32_t *tab = table(m, c, t); uint16_t *h = history(m, c, t);
    int64_t bad = 0; uint32_t f[3];
    for (int j = 0; j < n; j++) {
        uint32_t x = h[j];
        uint64_t tot = freqs(m, tab, x, f);
        int s;
        if (d) { s = dec_sym(d, f, tot); out[j] = (uint8_t)s; bad += (s != sym[j]); }
        else {
            s = sym[j];
            if (e) { uint64_t lo = 0; for (int k = 0; k < s; k++) lo += f[k]; enc_sym(e, lo, lo + f[s], tot); }
        }
        m->inc[x * 3 + s] += m->one;
        push(m, h, j, s);
    }
    decay(m, tab);
    return bad;
}

/* ---- public interface --------------------------------------------------------------------------------------------- */
typedef struct {
    Model enc[NDMAX], dec[NDMAX];
    int Lmax, T, nclients; int32_t *tsize; int64_t maxn, cap;
    uint8_t *buf, *tmp; int *pick; int64_t chosen[NDMAX];
} Coder;

void *coder_new(int nclients, int T, const int32_t *tsize, int Lmax, int S) {
    if (Lmax < 0 || Lmax >= NDMAX) return NULL;
    Coder *h = calloc(1, sizeof(Coder));
    h->Lmax = Lmax; h->T = T; h->nclients = nclients;
    h->tsize = malloc(T * sizeof(int32_t)); memcpy(h->tsize, tsize, T * sizeof(int32_t));
    int64_t total = 0;
    for (int t = 0; t < T; t++) { total += tsize[t]; if (tsize[t] > h->maxn) h->maxn = tsize[t]; }
    for (int L = 0; L <= Lmax; L++) { model_init(&h->enc[L], nclients, T, tsize, L, S); model_init(&h->dec[L], nclients, T, tsize, L, S); }
    h->cap = total + 64 * T + 1024;                                 /* bytes: far above any message (< 2 bits/symbol) */
    h->buf = malloc(h->cap); h->tmp = malloc(h->maxn); h->pick = malloc(T * sizeof(int));
    return h;
}

/* one message of client cid: sym = the symbols of all T layers, concatenated in layer order.
 * Writes the message size in bits (padded code + 16 per layer) to *bits; returns the number of decoding mismatches. */
int64_t coder_message(void *hv, int cid, const uint8_t *sym, int64_t *bits) {
    Coder *h = hv; int64_t bad = 0, off = 0;
    memset(h->buf, 0, h->cap);
    Enc e = {0, TOP, 0, 0, h->buf, h->cap};
    for (int t = 0; t < h->T; t++) {
        const uint8_t *sy = sym + off; int n = h->tsize[t];
        int best = 0; double bc = 1e300;
        for (int L = 0; L <= h->Lmax; L++) { double cst = dry(&h->enc[L], cid, t, n, sy); if (cst < bc) { bc = cst; best = L; } }
        h->pick[t] = best; h->chosen[best]++;
        enc_sym(&e, (uint64_t)best, (uint64_t)best + 1, 16);                 /* depth: 4 bits */
        layer(&h->enc[best], cid, t, n, sy, &e, NULL, NULL);
        for (int L = 0; L <= h->Lmax; L++) if (L != best) layer(&h->enc[L], cid, t, n, sy, NULL, NULL, NULL);
        off += n;
    }
    enc_finish(&e);
    if (e.nbits > h->cap * 8) return -1;
    int64_t nb = (e.nbits + 7) / 8 * 8;                                     /* whole bytes */
    Dec d; dec_init(&d, h->buf, nb);                                        /* the server side */
    off = 0;
    for (int t = 0; t < h->T; t++) {
        int n = h->tsize[t];
        int Ld = dec_uniform16(&d);
        if (Ld != h->pick[t] || Ld > h->Lmax) return -2;
        bad += layer(&h->dec[Ld], cid, t, n, sym + off, NULL, &d, h->tmp);
        for (int L = 0; L <= h->Lmax; L++) if (L != Ld) layer(&h->dec[L], cid, t, n, h->tmp, NULL, NULL, NULL);
        off += n;
    }
    *bits = nb + 16 * h->T;
    return bad;
}

/* how often each depth was chosen (Lmax + 1 values) */
void coder_chosen(void *hv, int64_t *out) { Coder *h = hv; for (int L = 0; L <= h->Lmax; L++) out[L] = h->chosen[L]; }

/* 0 when the encoder's and the decoder's counts are identical for every depth */
int64_t coder_check(void *hv) {
    Coder *h = hv; int64_t bad = 0;
    for (int L = 0; L <= h->Lmax; L++) {
        int64_t nt = (int64_t)h->nclients * h->T * h->enc[L].nctx * 3;
        if (memcmp(h->enc[L].tab, h->dec[L].tab, nt * sizeof(uint32_t))) bad++;
    }
    return bad;
}

void coder_free(void *hv) {
    Coder *h = hv;
    for (int L = 0; L <= h->Lmax; L++) { model_free(&h->enc[L]); model_free(&h->dec[L]); }
    free(h->tsize); free(h->buf); free(h->tmp); free(h->pick); free(h);
}
