// Barnes–Hut gravity on a linear BVH, rebuilt every step:
//
//   bounds_partial, bounds_final   bounding box of all particles
//   morton                         48-bit Morton key per particle
//   sort_histogram, sort_scan, sort_scatter (×12)
//                                  LSD radix sort of (key, index), 4 bits a pass
//   build                          Karras (2012) binary radix tree: n − 1 internal
//                                  nodes, one leaf per particle
//   leaves, then (advance, upward)×R
//                                  centers of mass and bounding boxes, bottom up
//   find_groups                    split the sorted particles into compact
//                                  groups: the largest nodes of ≤ GW particles
//   walk                           one tree walk per group, opening angle θ
//
// The bottom-up pass is a sequence of dispatches. Each dispatch handles the
// nodes whose children were both finished by an earlier dispatch, so every
// read of child data crosses a dispatch boundary. WGSL has no device-scope
// memory fence, which the usual single-dispatch "last thread up" climb
// would need. A node joins the work queue when its second child finishes;
// the queue is one array that grows from 0 to n − 1, and `advance` turns
// the entries appended by the last dispatch into the next indirect dispatch.
//
// Nodes: internal node i in 0..n−1 (root 0). A child index with the LEAF bit
// set is a leaf: sorted particle (child & ~LEAF).

struct TreeParams {
    n: u32,
    theta: f32,
    eps2: f32,
    g: f32,
    // Nodes with at most this many particles are summed directly when opened.
    bucket: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct SortParams {
    n: u32,
    shift: u32,
    blocks: u32,
    _pad: u32,
}

struct Bounds {
    lo: vec4<f32>,
    hi: vec4<f32>,
}

struct Node {
    // Center of mass and mass.
    com: vec4<f32>,
    left: u32,
    right: u32,
    // first sorted particle | min(count, 255) << 24
    range: u32,
    // Squared opening radius: a particle farther than this from `com` may
    // use the monopole.
    rcrit2: f32,
}

struct NodeBox {
    lo: vec4<f32>,
    hi: vec4<f32>,
}

struct QueueState {
    head: u32,
    end: u32,
    tail: atomic<u32>,
    // Interactions summed by the walk (diagnostics), in units of 64.
    interactions: atomic<u32>,
    // Next particle group for the persistent walk workgroups to take.
    next_group: atomic<u32>,
    // Groups whose stack overflowed and fell back to per-particle walks.
    fallbacks: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: TreeParams;
@group(0) @binding(1) var<uniform> sp: SortParams;
@group(0) @binding(2) var<storage, read> pos: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> acc: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> bounds_partials: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> bounds: Bounds;
@group(0) @binding(6) var<storage, read> keys_in: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> vals_in: array<u32>;
@group(0) @binding(8) var<storage, read_write> keys_out: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read_write> vals_out: array<u32>;
@group(0) @binding(10) var<storage, read_write> hist: array<u32>;
@group(0) @binding(11) var<storage, read_write> sorted_pos: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read_write> nodes: array<Node>;
@group(0) @binding(13) var<storage, read_write> boxes: array<NodeBox>;
// parent[i] for internal node i; parent[n − 1 + k] for leaf k.
@group(0) @binding(14) var<storage, read_write> parent: array<u32>;
@group(0) @binding(15) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(16) var<storage, read_write> queue: array<u32>;
@group(0) @binding(17) var<storage, read_write> qstate: QueueState;
@group(0) @binding(18) var<storage, read_write> args: array<u32>;
// Node stacks of the walk workgroups, GSTACK entries each.
@group(0) @binding(19) var<storage, read_write> walk_stack: array<u32>;
// group_at[k]: the size of the group starting at sorted particle k, else 0.
@group(0) @binding(20) var<storage, read_write> group_at: array<u32>;

const WG: u32 = 256u;
const LEAF: u32 = 0x80000000u;
const STACK: u32 = 96u;
const BIG: f32 = 3.0e38;

// ---- bounding box ----

var<workgroup> red_lo: array<vec3<f32>, WG>;
var<workgroup> red_hi: array<vec3<f32>, WG>;

fn reduce_bounds(lid: u32) {
    for (var stride = WG / 2u; stride > 0u; stride >>= 1u) {
        workgroupBarrier();
        if (lid < stride) {
            red_lo[lid] = min(red_lo[lid], red_lo[lid + stride]);
            red_hi[lid] = max(red_hi[lid], red_hi[lid + stride]);
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(WG)
fn bounds_partial(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    var lo = vec3<f32>(BIG);
    var hi = vec3<f32>(-BIG);
    if (gid.x < params.n) {
        let p = pos[gid.x].xyz;
        lo = p;
        hi = p;
    }
    red_lo[lid.x] = lo;
    red_hi[lid.x] = hi;
    reduce_bounds(lid.x);
    if (lid.x == 0u) {
        bounds_partials[2u * wid.x] = vec4<f32>(red_lo[0], 0.0);
        bounds_partials[2u * wid.x + 1u] = vec4<f32>(red_hi[0], 0.0);
    }
}

@compute @workgroup_size(WG)
fn bounds_final(@builtin(local_invocation_id) lid: vec3<u32>) {
    let groups = (params.n + WG - 1u) / WG;
    var lo = vec3<f32>(BIG);
    var hi = vec3<f32>(-BIG);
    for (var k = lid.x; k < groups; k += WG) {
        lo = min(lo, bounds_partials[2u * k].xyz);
        hi = max(hi, bounds_partials[2u * k + 1u].xyz);
    }
    red_lo[lid.x] = lo;
    red_hi[lid.x] = hi;
    reduce_bounds(lid.x);
    if (lid.x == 0u) {
        bounds = Bounds(vec4<f32>(red_lo[0], 0.0), vec4<f32>(red_hi[0], 0.0));
    }
}

// ---- Morton keys: 16 bits per axis in a cube around the bounding box ----

@compute @workgroup_size(WG)
fn morton(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= params.n) {
        return;
    }
    let ext = bounds.hi.xyz - bounds.lo.xyz;
    let size = max(max(ext.x, ext.y), max(ext.z, 1.0e-30));
    let cell = clamp(
        (pos[k].xyz - bounds.lo.xyz) * (65535.0 / size),
        vec3<f32>(0.0),
        vec3<f32>(65535.0),
    );
    let c = vec3<u32>(cell);
    var lo = 0u;
    var hi = 0u;
    for (var b = 0u; b < 16u; b++) {
        for (var axis = 0u; axis < 3u; axis++) {
            let bit = (c[axis] >> b) & 1u;
            let at = 3u * b + (2u - axis);
            if (at < 32u) {
                lo |= bit << at;
            } else {
                hi |= bit << (at - 32u);
            }
        }
    }
    keys_out[k] = vec2<u32>(lo, hi);
    vals_out[k] = k;
}

// ---- LSD radix sort, 4 bits per pass, stable ----
// Each workgroup sorts a block of WG keys. hist is digit-major:
// hist[digit * blocks + block], so its exclusive scan gives every block's
// output offset for every digit.

fn digit(key: vec2<u32>) -> u32 {
    if (sp.shift >= 32u) {
        return (key.y >> (sp.shift - 32u)) & 15u;
    }
    return (key.x >> sp.shift) & 15u;
}

var<workgroup> local_hist: array<atomic<u32>, 16>;

@compute @workgroup_size(WG)
fn sort_histogram(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    if (lid.x < 16u) {
        atomicStore(&local_hist[lid.x], 0u);
    }
    workgroupBarrier();
    if (gid.x < sp.n) {
        atomicAdd(&local_hist[digit(keys_in[gid.x])], 1u);
    }
    workgroupBarrier();
    if (lid.x < 16u) {
        hist[lid.x * sp.blocks + wid.x] = atomicLoad(&local_hist[lid.x]);
    }
}

var<workgroup> scan_buf: array<u32, WG>;

// Exclusive scan of the 16 · blocks histogram in one workgroup: each
// thread sums a contiguous chunk, the chunk sums are scanned in shared
// memory, and each thread writes its chunk back.
@compute @workgroup_size(WG)
fn sort_scan(@builtin(local_invocation_id) lid: vec3<u32>) {
    let total = 16u * sp.blocks;
    let chunk = (total + WG - 1u) / WG;
    let start = min(lid.x * chunk, total);
    let stop = min(start + chunk, total);
    var sum = 0u;
    for (var i = start; i < stop; i++) {
        sum += hist[i];
    }
    scan_buf[lid.x] = sum;
    workgroupBarrier();
    for (var off = 1u; off < WG; off <<= 1u) {
        var v = 0u;
        if (lid.x >= off) {
            v = scan_buf[lid.x - off];
        }
        workgroupBarrier();
        scan_buf[lid.x] += v;
        workgroupBarrier();
    }
    var run = scan_buf[lid.x] - sum;
    for (var i = start; i < stop; i++) {
        let h = hist[i];
        hist[i] = run;
        run += h;
    }
}

// 16 digits × 8 words: bit t of word (t / 32) is set if key t has the digit.
var<workgroup> masks: array<atomic<u32>, 128>;

@compute @workgroup_size(WG)
fn sort_scatter(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    if (lid.x < 128u) {
        atomicStore(&masks[lid.x], 0u);
    }
    workgroupBarrier();
    let valid = gid.x < sp.n;
    var key = vec2<u32>(0u);
    var d = 0u;
    let word = lid.x / 32u;
    let bit = lid.x % 32u;
    if (valid) {
        key = keys_in[gid.x];
        d = digit(key);
        atomicOr(&masks[d * 8u + word], 1u << bit);
    }
    workgroupBarrier();
    if (!valid) {
        return;
    }
    // Rank among the earlier keys of this block with the same digit.
    var rank = 0u;
    for (var w = 0u; w < word; w++) {
        rank += countOneBits(atomicLoad(&masks[d * 8u + w]));
    }
    rank += countOneBits(atomicLoad(&masks[d * 8u + word]) & ((1u << bit) - 1u));
    let dst = hist[d * sp.blocks + wid.x] + rank;
    keys_out[dst] = key;
    vals_out[dst] = vals_in[gid.x];
}

// ---- Karras (2012) radix tree over the sorted keys ----

// Length of the common prefix of sorted keys i and j, with ties broken by
// the indices themselves so every key is distinct; −1 out of range.
fn delta(i: i32, j: i32) -> i32 {
    if (j < 0 || j >= i32(params.n)) {
        return -1;
    }
    let a = keys_in[u32(i)];
    let b = keys_in[u32(j)];
    let hi = a.y ^ b.y;
    if (hi != 0u) {
        return i32(countLeadingZeros(hi));
    }
    let lo = a.x ^ b.x;
    if (lo != 0u) {
        return 32 + i32(countLeadingZeros(lo));
    }
    return 64 + i32(countLeadingZeros(u32(i) ^ u32(j)));
}

fn slot(child: u32) -> u32 {
    if ((child & LEAF) != 0u) {
        return params.n - 1u + (child & ~LEAF);
    }
    return child;
}

@compute @workgroup_size(WG)
fn build(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.n;
    if (gid.x == 0u) {
        qstate.head = 0u;
        qstate.end = 0u;
        atomicStore(&qstate.tail, 0u);
        atomicStore(&qstate.interactions, 0u);
        atomicStore(&qstate.next_group, 0u);
        atomicStore(&qstate.fallbacks, 0u);
    }
    if (gid.x + 1u >= n) {
        return;
    }
    atomicStore(&counters[gid.x], 0u);
    let i = i32(gid.x);
    // Direction of the node's range, and its other end j.
    let d = select(-1, 1, delta(i, i + 1) > delta(i, i - 1));
    let dmin = delta(i, i - d);
    var lmax = 2;
    while (delta(i, i + lmax * d) > dmin) {
        lmax *= 2;
    }
    var l = 0;
    for (var t = lmax / 2; t >= 1; t /= 2) {
        if (delta(i, i + (l + t) * d) > dmin) {
            l += t;
        }
    }
    let j = i + l * d;
    // Split: the last position sharing more than the node's prefix with i.
    let dnode = delta(i, j);
    var s = 0;
    var t = l;
    loop {
        t = (t + 1) / 2;
        if (delta(i, i + (s + t) * d) > dnode) {
            s += t;
        }
        if (t <= 1) {
            break;
        }
    }
    let gamma = i + s * d + min(d, 0);
    let first = min(i, j);
    let last = max(i, j);
    var left = u32(gamma);
    if (first == gamma) {
        left |= LEAF;
    }
    var right = u32(gamma + 1);
    if (last == gamma + 1) {
        right |= LEAF;
    }
    nodes[gid.x].left = left;
    nodes[gid.x].right = right;
    nodes[gid.x].range = u32(first) | (min(u32(last - first + 1), 255u) << 24u);
    parent[slot(left)] = gid.x;
    parent[slot(right)] = gid.x;
}

// ---- bottom-up: centers of mass, boxes and opening radii ----

// Queue node p once both of its children are done (the second arrival).
fn arrive(p: u32) {
    if (atomicAdd(&counters[p], 1u) == 1u) {
        let q = atomicAdd(&qstate.tail, 1u);
        queue[q] = p;
    }
}

@compute @workgroup_size(WG)
fn leaves(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.n;
    let k = gid.x;
    if (k >= n) {
        return;
    }
    sorted_pos[k] = pos[vals_in[k]];
    arrive(parent[n - 1u + k]);
}

@compute @workgroup_size(1)
fn advance() {
    let end = atomicLoad(&qstate.tail);
    let head = qstate.end;
    qstate.head = head;
    qstate.end = end;
    args[0] = (end - head + WG - 1u) / WG;
    args[1] = 1u;
    args[2] = 1u;
}

struct Child {
    com: vec4<f32>,
    lo: vec3<f32>,
    hi: vec3<f32>,
}

fn child(c: u32) -> Child {
    if ((c & LEAF) != 0u) {
        let p = sorted_pos[c & ~LEAF];
        return Child(p, p.xyz, p.xyz);
    }
    let b = boxes[c];
    return Child(nodes[c].com, b.lo.xyz, b.hi.xyz);
}

@compute @workgroup_size(WG)
fn upward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = qstate.head + gid.x;
    if (i >= qstate.end) {
        return;
    }
    let node = queue[i];
    let a = child(nodes[node].left);
    let b = child(nodes[node].right);
    let m = a.com.w + b.com.w;
    let lo = min(a.lo, b.lo);
    let hi = max(a.hi, b.hi);
    let center = 0.5 * (lo + hi);
    var com = center;
    if (m > 0.0) {
        com = (a.com.w * a.com.xyz + b.com.w * b.com.xyz) / m;
    }
    // Opening radius l/θ + δ, where δ is the offset of the center of mass
    // from the box center (Barnes 1994): safe for lopsided nodes.
    let ext = hi - lo;
    let size = max(ext.x, max(ext.y, ext.z));
    let rcrit = size / params.theta + length(com - center);
    nodes[node].com = vec4<f32>(com, m);
    nodes[node].rcrit2 = rcrit * rcrit;
    boxes[node] = NodeBox(vec4<f32>(lo, 0.0), vec4<f32>(hi, 0.0));
    if (node != 0u) {
        arrive(parent[node]);
    }
}

// ---- particle groups for the walk ----

fn node_count(i: u32) -> u32 {
    return nodes[i].range >> 24u;
}

// The group holding sorted particle k is its highest ancestor with at most
// GW particles (or the leaf itself, if its parent has more). Groups are tree
// nodes, so they are compact in space: a run of GW consecutive particles
// can straddle a Morton cell boundary and span half the system.
@compute @workgroup_size(WG)
fn find_groups(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.n;
    let k = gid.x;
    if (k >= n) {
        return;
    }
    var first = k;
    var count = 1u;
    var node = n - 1u + k;
    loop {
        if (node == 0u) {
            break;
        }
        let p = parent[node];
        let c = node_count(p);
        if (c > GW) {
            break;
        }
        node = p;
        first = nodes[p].range & 0xffffffu;
        count = c;
    }
    group_at[k] = select(0u, count, first == k);
}

// ---- tree walk ----

fn pull(d: vec3<f32>, m: f32, a: ptr<function, vec4<f32>>) {
    let inv_r = inverseSqrt(dot(d, d) + params.eps2);
    let m_inv_r = m * inv_r;
    *a += vec4<f32>((m_inv_r * inv_r * inv_r) * d, -m_inv_r);
}

// One particle's own walk with a private stack: the fallback when a
// group's shared stack overflows.
fn walk_alone(pi: vec4<f32>) -> vec4<f32> {
    var a = vec4<f32>(0.0);
    var stack: array<u32, STACK>;
    stack[0] = 0u;
    var top = 1u;
    while (top > 0u) {
        top -= 1u;
        let nd = nodes[stack[top]];
        let d = nd.com.xyz - pi.xyz;
        if (dot(d, d) > nd.rcrit2) {
            pull(d, nd.com.w, &a);
            continue;
        }
        let count = nd.range >> 24u;
        if (count <= params.bucket) {
            let first = nd.range & 0xffffffu;
            for (var j = first; j < first + count; j++) {
                let q = sorted_pos[j];
                pull(q.xyz - pi.xyz, q.w, &a);
            }
            continue;
        }
        for (var c = 0u; c < 2u; c++) {
            let ch = select(nd.right, nd.left, c == 0u);
            if ((ch & LEAF) != 0u) {
                let q = sorted_pos[ch & ~LEAF];
                pull(q.xyz - pi.xyz, q.w, &a);
            } else if (top < STACK) {
                stack[top] = ch;
                top += 1u;
            }
        }
    }
    return a;
}

// Group walk (as in Bonsai, Bédorf et al. 2012): a workgroup takes GW
// consecutive sorted particles, which are close together, and walks the
// tree once for all of them. A node is accepted if it passes the opening
// test from every point of the group's bounding box, so each particle's
// error is no worse than with its own walk. Accepted nodes and the
// particles of opened buckets go into a shared interaction list, which is
// summed in tiles like direct summation: coherent loads, no divergence.
//
// The workgroups are persistent: a fixed number run, each taking groups
// from a counter until none are left, so each owns a node stack in global
// memory. That keeps shared memory small (about 7 KiB), so more
// workgroups fit on each GPU core to hide memory and arithmetic latency.

const GW: u32 = 64u;
// Opened nodes with at most this many particles add them to the list.
const GBUCKET: u32 = 8u;
// Sum the list once it holds this many entries. One round of GW threads
// adds at most GW · GBUCKET more.
const LIST_FLUSH: u32 = 1024u;
const LIST_SIZE: u32 = LIST_FLUSH + GW * GBUCKET;
const GSTACK: u32 = 4096u;

var<workgroup> g_tile: array<vec4<f32>, GW>;
var<workgroup> g_list: array<u32, LIST_SIZE>;
var<workgroup> g_list_n: atomic<u32>;
var<workgroup> g_stack_n: atomic<u32>;
var<workgroup> g_overflow: atomic<u32>;
var<workgroup> g_box: array<vec4<f32>, 2>;
// (stack size, list size, overflow, unused), broadcast to all threads.
var<workgroup> g_state: vec4<u32>;
var<workgroup> g_group: u32;

fn list_push(r: u32) {
    let i = atomicAdd(&g_list_n, 1u);
    g_list[i] = r;
}

fn stack_push(base: u32, node: u32) {
    let i = atomicAdd(&g_stack_n, 1u);
    if (i < GSTACK) {
        walk_stack[base + i] = node;
    } else {
        atomicStore(&g_overflow, 1u);
    }
}

// Synchronise (including the stack in storage memory) and share the
// stack size, list size and overflow flag.
fn broadcast(lid: u32) -> vec4<u32> {
    storageBarrier();
    workgroupBarrier();
    if (lid == 0u) {
        g_state = vec4<u32>(
            atomicLoad(&g_stack_n),
            atomicLoad(&g_list_n),
            atomicLoad(&g_overflow),
            0u,
        );
    }
    return workgroupUniformLoad(&g_state);
}

// Sum the first `len` list entries onto this thread's particle.
fn flush(lid: u32, len: u32, pi: vec4<f32>, a: ptr<function, vec4<f32>>) {
    for (var t = 0u; t < len; t += GW) {
        let e = t + lid;
        var q = vec4<f32>(0.0);
        if (e < len) {
            let r = g_list[e];
            if ((r & LEAF) != 0u) {
                q = sorted_pos[r & ~LEAF];
            } else {
                q = nodes[r].com;
            }
        }
        g_tile[lid] = q;
        workgroupBarrier();
        // A fixed trip count (the padding has zero mass) lets the compiler
        // unroll and overlap the reciprocal square roots.
        for (var k = 0u; k < GW; k++) {
            let qk = g_tile[k];
            pull(qk.xyz - pi.xyz, qk.w, a);
        }
        workgroupBarrier();
    }
}

// Squared distance from p to the nearest point of the group's box.
fn box_dist2(p: vec3<f32>) -> f32 {
    let d = max(g_box[0].xyz - p, vec3<f32>(0.0)) + max(p - g_box[1].xyz, vec3<f32>(0.0));
    return dot(d, d);
}

// Forces on the group of `count` sorted particles from `first`.
// Workgroup-uniform control flow throughout.
fn walk_group(lid: u32, first: u32, count: u32, base: u32) {
    let k = first + lid;
    let valid = lid < count;
    var pi = vec4<f32>(0.0);
    if (valid) {
        pi = sorted_pos[k];
    }

    // The group's bounding box: min, then max, through the tile.
    g_tile[lid] = select(vec4<f32>(BIG), pi, valid);
    for (var s = GW / 2u; s > 0u; s >>= 1u) {
        workgroupBarrier();
        if (lid < s) {
            g_tile[lid] = min(g_tile[lid], g_tile[lid + s]);
        }
    }
    workgroupBarrier();
    if (lid == 0u) {
        g_box[0] = g_tile[0];
    }
    workgroupBarrier();
    g_tile[lid] = select(vec4<f32>(-BIG), pi, valid);
    for (var s = GW / 2u; s > 0u; s >>= 1u) {
        workgroupBarrier();
        if (lid < s) {
            g_tile[lid] = max(g_tile[lid], g_tile[lid + s]);
        }
    }
    workgroupBarrier();
    if (lid == 0u) {
        g_box[1] = g_tile[0];
        walk_stack[base] = 0u;
        atomicStore(&g_stack_n, 1u);
        atomicStore(&g_list_n, 0u);
        atomicStore(&g_overflow, 0u);
    }

    var a = vec4<f32>(0.0);
    var listed = 0u;
    loop {
        let st = broadcast(lid);
        if (st.x == 0u || st.z != 0u) {
            break;
        }
        // Pop up to GW nodes off the top (depth first keeps the stack small).
        let take = min(st.x, GW);
        let top = st.x - take;
        let have = lid < take;
        var node = 0u;
        if (have) {
            node = walk_stack[base + top + lid];
        }
        storageBarrier();
        if (lid == 0u) {
            atomicStore(&g_stack_n, top);
        }
        workgroupBarrier();
        if (have) {
            // One atomic per thread for all of its list entries: shared
            // atomics on one address serialise across the workgroup.
            let nd = nodes[node];
            let count = nd.range >> 24u;
            if (box_dist2(nd.com.xyz) > nd.rcrit2) {
                list_push(node);
            } else if (count <= GBUCKET) {
                let first = nd.range & 0xffffffu;
                let at = atomicAdd(&g_list_n, count);
                for (var j = 0u; j < count; j++) {
                    g_list[at + j] = (first + j) | LEAF;
                }
            } else {
                let l = nd.left;
                let r = nd.right;
                let leaves = u32((l & LEAF) != 0u) + u32((r & LEAF) != 0u);
                if (leaves > 0u) {
                    var at = atomicAdd(&g_list_n, leaves);
                    if ((l & LEAF) != 0u) {
                        g_list[at] = l;
                        at += 1u;
                    }
                    if ((r & LEAF) != 0u) {
                        g_list[at] = r;
                    }
                }
                if ((l & LEAF) == 0u) {
                    stack_push(base, l);
                }
                if ((r & LEAF) == 0u) {
                    stack_push(base, r);
                }
            }
        }
        let after = broadcast(lid);
        if (after.y >= LIST_FLUSH) {
            listed += after.y;
            flush(lid, after.y, pi, &a);
            if (lid == 0u) {
                atomicStore(&g_list_n, 0u);
            }
        }
    }
    let last = broadcast(lid);
    if (last.z != 0u) {
        // Too many open nodes for the stack: walk one by one.
        if (valid) {
            a = walk_alone(pi);
        }
        if (lid == 0u) {
            atomicAdd(&qstate.fallbacks, 1u);
        }
    } else {
        listed += last.y;
        flush(lid, last.y, pi, &a);
    }
    if (lid == 0u) {
        atomicAdd(&qstate.interactions, (listed * count + 32u) / 64u);
    }
    if (valid) {
        // The particle met itself at distance 0: remove its −m/ε.
        let phi = a.w + pi.w * inverseSqrt(params.eps2);
        acc[vals_in[k]] = vec4<f32>(params.g * a.xyz, params.g * phi);
    }
}

var<workgroup> g_next: atomic<u32>;

// Each workgroup takes chunks of GW sorted positions in order and walks
// the groups that start in them (a group may run into the next chunk).
@compute @workgroup_size(GW)
fn walk(@builtin(local_invocation_id) lid3: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let n = params.n;
    let lid = lid3.x;
    let chunks = (n + GW - 1u) / GW;
    let base = wid.x * GSTACK;
    loop {
        workgroupBarrier();
        if (lid == 0u) {
            g_group = atomicAdd(&qstate.next_group, 1u);
        }
        let chunk = workgroupUniformLoad(&g_group);
        if (chunk >= chunks) {
            break;
        }
        let at = chunk * GW + lid;
        var size = 0u;
        if (at < n) {
            size = group_at[at];
        }
        // Visit the group starts in this chunk in order.
        var cursor = 0u;
        loop {
            workgroupBarrier();
            if (lid == 0u) {
                atomicStore(&g_next, GW);
            }
            workgroupBarrier();
            if (size != 0u && lid >= cursor) {
                atomicMin(&g_next, lid);
            }
            workgroupBarrier();
            if (lid == 0u) {
                g_group = atomicLoad(&g_next);
            }
            let next = workgroupUniformLoad(&g_group);
            if (next >= GW) {
                break;
            }
            workgroupBarrier();
            if (lid == next) {
                g_group = size;
            }
            let count = workgroupUniformLoad(&g_group);
            walk_group(lid, chunk * GW + next, count, base);
            cursor = next + 1u;
        }
    }
}
