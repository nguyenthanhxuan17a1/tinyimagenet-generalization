/* TinyResidual-18 (to hop day du, seed 17) chay bang JavaScript thuan.
   Trong so: weights.bin, float32 little-endian, BN da gop vao conv.
   Thu tu: stem (w, b), 8 khoi x 2 conv (w, b), fc (w, b). */
(function (root) {
  'use strict';
  var LAYOUT = [[32, 1], [32, 1], [64, 2], [64, 1], [128, 2], [128, 1], [256, 2], [256, 1]];

  function build(buf) {
    var o = 0;
    function take(n) { var v = buf.subarray(o, o + n); o += n; return v; }
    function conv(cin, cout, s) { return { w: take(cout * cin * 9), b: take(cout), cin: cin, cout: cout, s: s }; }
    var stem = conv(3, 32, 1), blocks = [], cin = 32;
    for (var i = 0; i < LAYOUT.length; i++) {
      var cout = LAYOUT[i][0], s = LAYOUT[i][1];
      blocks.push({ c1: conv(cin, cout, s), c2: conv(cout, cout, 1), cin: cin, cout: cout, s: s });
      cin = cout;
    }
    var fcw = take(200 * 256), fcb = take(200);
    if (o !== buf.length) throw new Error('weights.bin khong dung kich thuoc: ' + o + ' / ' + buf.length);
    return { stem: stem, blocks: blocks, fcw: fcw, fcb: fcb };
  }

  // Tich chap 3x3, dem 1, buoc s; x co dang (cin, h, w)
  function conv3(c, x, h, w) {
    var s = c.s, ho = Math.floor((h - 1) / s) + 1, wo = Math.floor((w - 1) / s) + 1;
    var hw = h * w, howo = ho * wo, y = new Float32Array(c.cout * howo);
    for (var co = 0; co < c.cout; co++) {
      var yb = co * howo;
      y.fill(c.b[co], yb, yb + howo);
      for (var ci = 0; ci < c.cin; ci++) {
        var xb = ci * hw, wb = (co * c.cin + ci) * 9;
        for (var ky = 0; ky < 3; ky++) {
          var oyS = Math.max(0, Math.ceil((1 - ky) / s)), oyE = Math.min(ho - 1, Math.floor((h - ky) / s));
          for (var kx = 0; kx < 3; kx++) {
            var wv = c.w[wb + ky * 3 + kx];
            if (wv === 0) continue;
            var oxS = Math.max(0, Math.ceil((1 - kx) / s)), oxE = Math.min(wo - 1, Math.floor((w - kx) / s));
            for (var oy = oyS; oy <= oyE; oy++) {
              var xr = xb + (oy * s + ky - 1) * w + kx - 1, yr = yb + oy * wo, ox;
              if (s === 1) { for (ox = oxS; ox <= oxE; ox++) y[yr + ox] += wv * x[xr + ox]; }
              else { for (ox = oxS; ox <= oxE; ox++) y[yr + ox] += wv * x[xr + ox * s]; }
            }
          }
        }
      }
    }
    return { y: y, h: ho, w: wo };
  }

  function relu(a) { for (var i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0; }

  // Anh RGBA 64x64 (ImageData.data) -> tensor (3, 64, 64), chuan hoa (v/255 - 0.5)/0.5 nhu luc huan luyen
  function preprocess(rgba) {
    var n = 64 * 64, x = new Float32Array(3 * n);
    for (var i = 0; i < n; i++) {
      x[i] = rgba[4 * i] / 127.5 - 1;
      x[n + i] = rgba[4 * i + 1] / 127.5 - 1;
      x[2 * n + i] = rgba[4 * i + 2] / 127.5 - 1;
    }
    return x;
  }

  function forward(net, x) {
    var t = conv3(net.stem, x, 64, 64); relu(t.y);
    var cur = t.y, h = 64, w = 64;
    for (var b = 0; b < net.blocks.length; b++) {
      var blk = net.blocks[b];
      var a = conv3(blk.c1, cur, h, w); relu(a.y);
      var c = conv3(blk.c2, a.y, a.h, a.w), y = c.y, ho = c.h, wo = c.w, s = blk.s;
      // nhanh tat khong tham so: lay mau thua theo buoc s, cac kenh them vao bang 0
      for (var ci = 0; ci < blk.cin; ci++) {
        var xb = ci * h * w, yb = ci * ho * wo;
        for (var oy = 0; oy < ho; oy++) for (var ox = 0; ox < wo; ox++) y[yb + oy * wo + ox] += cur[xb + oy * s * w + ox * s];
      }
      relu(y); cur = y; h = ho; w = wo;
    }
    var g = new Float32Array(256), hw = h * w;
    for (var k = 0; k < 256; k++) { var sum = 0; for (var i = 0; i < hw; i++) sum += cur[k * hw + i]; g[k] = sum / hw; }
    var logits = new Float32Array(200);
    for (var j = 0; j < 200; j++) { var v = net.fcb[j]; for (var q = 0; q < 256; q++) v += net.fcw[j * 256 + q] * g[q]; logits[j] = v; }
    return logits;
  }

  function softmax(z) {
    var m = -Infinity, i, p = new Float64Array(z.length), s = 0;
    for (i = 0; i < z.length; i++) if (z[i] > m) m = z[i];
    for (i = 0; i < z.length; i++) { p[i] = Math.exp(z[i] - m); s += p[i]; }
    for (i = 0; i < z.length; i++) p[i] /= s;
    return p;
  }

  var api = { build: build, preprocess: preprocess, forward: forward, softmax: softmax };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.TinyNet = api;
})(this);
