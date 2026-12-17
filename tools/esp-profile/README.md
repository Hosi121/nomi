# esp-profile

For a quantized model, [verify_profile.py](../verify_profile.py) emits a validated inference lane. Run `target/release/esp-profile wall DIR/trace-2c.json 1 1 category` to group its spans by operator. [Build and replay instructions](../../docs/verify-profile.ja.md) · [Sample instruction addresses for a single operator](../../docs/verify-profile.ja.md#演算内で繰り返し実行される命令を調べる)

Profile an ESP-IDF app from the host. Build with `cargo build --release --locked -p esp-profile` and `idf.py build merge-bin`. With ESP-EMU on PATH:

```sh
p=target/release/esp-profile
$p record crc.json --chip esp32p4 --firmware build/merged-binary.bin \
  --elf build/crc_demo.elf --exit-on 'CRC 6b80385a' --timeout 60s --trace-pc-period 4
$p functions crc.json
$p pcs crc.json crc32_update
$p wall request.json 1 1 name
```

Use your app's matching ELF and UART completion marker. `functions` ranks retained PC samples from boot to marker. `pcs` shows their distribution within one function. For latency, `wall` reads a Chrome Trace Event JSON lane (PID, TID), subtracts nested spans and estimates whole-request speedup from self time. Choose a lane that waits for the complete request. [CRC example](examples/crc.c) · [Export a YOLO operator trace](../profile_int8.py)
