#!/usr/bin/env python3
"""Send a test wind speed (4 to 6 m/s, one cycle every 10 s) over the GPIO serial port, 200 lines per second.
From COMP0219_Tutorials/pi_serial_cable/README.md section 3.4."""
import math
import time

import serial

SECONDS = 60
RATE = 200                                       # lines per second

port = serial.Serial("/dev/ttyAMA0", 115200)     # the serial port on pins 8 and 10
start = time.monotonic()
for n in range(SECONDS * RATE):
    speed = 5 + math.sin(2 * math.pi * (n / RATE) / 10)
    port.write(f"{speed:.3f}\n".encode())        # one wind speed in m/s, then a new line
    time.sleep(max(0.0, start + (n + 1) / RATE - time.monotonic()))
print(f"Done: sent {SECONDS * RATE} lines.")
