// Captures mic audio, downsamples to 16 kHz mono PCM16 and posts ~40 ms chunks to the main thread.
class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.buf = [];
    this.pos = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    // simple linear-interpolation resampler
    while (this.pos < ch.length - 1) {
      const i = Math.floor(this.pos), f = this.pos - i;
      this.buf.push(ch[i] * (1 - f) + ch[i + 1] * f);
      this.pos += this.ratio;
    }
    this.pos -= ch.length;
    if (this.buf.length >= 640) {            // 40 ms at 16 kHz
      const out = new Int16Array(this.buf.length);
      for (let i = 0; i < this.buf.length; i++) {
        const s = Math.max(-1, Math.min(1, this.buf[i]));
        out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      this.port.postMessage(out.buffer, [out.buffer]);
      this.buf = [];
    }
    return true;
  }
}
registerProcessor("mic-processor", MicProcessor);
