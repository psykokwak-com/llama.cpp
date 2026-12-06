#!/usr/bin/env bash
PID=$1; OUT=$2
T=/sys/kernel/tracing
m0=$(awk "{print \$10}" /proc/$PID/stat)
sudo -n sh -c "echo 0 > $T/tracing_on; echo > $T/trace; echo 16384 > $T/buffer_size_kb; echo 'comm == \"llama-server\"' > $T/events/kprobes/pfprobe/filter; echo 1 > $T/events/kprobes/pfprobe/enable; echo 1 > $T/tracing_on; sleep 1; echo 0 > $T/tracing_on; echo 0 > $T/events/kprobes/pfprobe/enable; echo 0 > $T/events/kprobes/pfprobe/filter; cat $T/trace > $OUT; echo > $T/trace"
m1=$(awk "{print \$10}" /proc/$PID/stat); echo "minflt_window=$((m1 - m0))" > $OUT.minflt
cat /proc/$PID/maps > $OUT.maps
