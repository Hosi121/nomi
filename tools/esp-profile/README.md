# esp-profile

Find hot functions in an ESP firmware and estimate how much a change could shorten a timed operation. The Rust CLI runs on your computer. It can record an ordinary ESP-IDF application using ESP-EMU and its matching ELF, or read timing spans from any application that writes Chrome Trace Event JSON. The target application needs no profiling library for PC sampling.

## Find a hot function

Build the CLI with `cargo build --release --locked -p esp-profile` at the workspace root. Build your own ESP-IDF project with `idf.py build merge-bin`. With ESP-EMU 1.4.0 on the PATH, use a UART message from your workload as the end of the recording. For example, a checksum test that prints its result can be profiled with these commands.

```sh
target/release/esp-profile record crc.json \
  --chip esp32p4 --firmware build/merged-binary.bin --elf build/crc_demo.elf \
  --exit-on 'CRC 6b80385a' --timeout 60s --trace-pc-period 4
target/release/esp-profile functions crc.json
target/release/esp-profile pcs crc.json crc32_update
riscv32-esp-elf-objdump -dS --disassemble=crc32_update build/crc_demo.elf
```

To try the [CRC workload](examples/crc.c) with ESP-IDF 5.5.2 and the P4 rev3 ROM bundled in ESP-EMU 1.4.0, run the following from the workspace root in an ESP-IDF shell. The example project names its ELF `hello_world.elf`; pass that ELF and the merged binary under `$demo/build` to the recorder.

```sh
demo=$(mktemp -d)
cp -R "$IDF_PATH/examples/get-started/hello_world/." "$demo"
cp tools/esp-profile/examples/crc.c "$demo/main/hello_world_main.c"
echo CONFIG_ESP32P4_SELECTS_REV_LESS_V3=n > "$demo/rev3.defaults"
idf.py -C "$demo" -B "$demo/build" -D IDF_TARGET=esp32p4 \
  -D SDKCONFIG_DEFAULTS="$demo/rev3.defaults" -D SDKCONFIG="$demo/rev3.sdkconfig" build merge-bin
```

For S3, pass `--chip esp32s3` and disassemble with `xtensa-esp32s3-elf-objdump`. Set `ESP_EMU` to choose the emulator executable and pass through its flash/PSRAM settings as needed. Supply a new trace filename. The recorder checks for the UART marker, a successful exit and complete JSON before saving. The raw trace also opens in Perfetto. [ESP-EMU trace guide](https://github.com/espressif/esp-emulator/blob/v1.4.0/docs/guides/HOST-INTERFACES.md) · [Perfetto trace formats](https://perfetto.dev/docs/getting-started/other-formats)

Sampling covers the run from boot through the marker, including idle, scheduling and logging. ESP-EMU 1.4.0 emitted up to 200 program counters in the histogram in these runs. The function table adds the retained counts by symbol. The PC table shows their distribution **within the selected symbol**. A repeatable workload that runs long enough to dominate startup gives a clearer picture. Names such as `<unknown>` keep their share of the denominator. Percentages in these tables describe sampled PCs. Use a wall-time interval to estimate latency gains on two cores.

## Estimate the effect on a complete operation

For spans timed by an application, pass a trace, process ID and thread ID. The trace may come from a board, emulator or desktop program. The command accepts a JSON event array or a `traceEvents` object, with synchronous complete events (`X`) or ordered begin/end events (`B` and `E`). Timestamps and durations are in microseconds.

```sh
target/release/esp-profile wall request.json 1 1 name
target/release/esp-profile wall request.json 1 1 category
```

Select a lane that waits for the work whose latency you care about. A request spanning 100 ms with a 40 ms child leaves 60 ms of self time in the parent. Doubling the speed of the child saves 20 ms and gives a predicted 1.25× speedup for the request. The tool subtracts nested children, includes gaps in the elapsed denominator and reports only one lane at a time. Crossing spans on the same lane are rejected. Enclose the complete request in a parent span if the measurement includes work before or after its children.

Nomi supplies an optional adapter that turns checked INT8 operator timings into this same trace format. [YOLO profile and reproduction steps](../../verification/README.md#yolo-operator-profile)
