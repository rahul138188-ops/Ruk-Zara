// The browser resamples microphone input to the AudioContext's 16 kHz clock.
class Capture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.size = options.processorOptions.seconds * sampleRate;
    this.buffer = new Int16Array(this.size);
    this.offset = 0;
    this.active = true;
    this.port.onmessage = () => {
      this.active = false;
      if (this.offset) this.port.postMessage(this.buffer.slice(0,this.offset).buffer);
      this.port.postMessage("flushed");
    };
  }
  process(inputs) {
    if (!this.active) return false;
    const channel = inputs[0][0];
    if (!channel) return true;
    for (const value of channel) {
      this.buffer[this.offset++] = Math.max(-32768,Math.min(32767,Math.round(value*32768)));
      if (this.offset === this.size) {
        this.port.postMessage(this.buffer.buffer,[this.buffer.buffer]);
        this.buffer = new Int16Array(this.size);
        this.offset = 0;
      }
    }
    return true;
  }
}
registerProcessor("rz-capture",Capture);
