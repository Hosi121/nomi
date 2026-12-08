# esp-profile

Profile an ESP-IDF app from the host. Build with `cargo build --release --locked -p esp-profile` and `idf.py build merge-bin`. With ESP-EMU on PATH:

```sh
p=target/release/esp-profile
$p record crc.json --chip esp32p4 --firmware build/merged-binary.bin \
  --elf build/crc_demo.elf --exit-on 'CRC 6b80385a' --timeout 60s --trace-pc-period 4
$p functions crc.json
$p pcs crc.json crc32_update
$p wall request.json 1 1 name
```

Use your app's matching ELF and UART completion marker. `functions` ranks retained PC samples from boot to marker. `pcs` shows their distribution within one function. For latency, `wall` reads a Chrome Trace Event JSON lane (PID, TID), subtracts nested spans and estimates whole-request speedup from self time. Choose a lane that waits for the complete request. [CRC example](examples/crc.c) · [YOLO operator profile](../../verification/README.md#yolo-operator-profile)
