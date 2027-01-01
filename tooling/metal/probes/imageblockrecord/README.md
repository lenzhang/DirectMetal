<!-- SPDX-License-Identifier: MIT -->
# imageblockrecord

A fragment function can keep a record of its own in tile memory (`[[imageblock_data]]`, an explicit imageblock). Maps does it in
its satellite, hybrid and 3D passes once the device answers `supportsFamily:` Apple1 with YES: five floats, 20 bytes, in a pass
with an `imageblockSampleLength` of 32. The driver keeps such a record in hidden colour attachments.

The probe draws such a pass and compares every pixel with the CPU: a full-screen draw clears the record, overlapping boxes add
to it in order, a blending draw without a record goes in between, and a last draw shows the sum as colour and depth. It does so
with 1 and 4 samples. No window, no root.

    ./build.sh /tmp/imageblockrecord && /tmp/imageblockrecord

`PASS` needs the pipelines' sample length, all command buffers completed and no wrong pixel; the exit code is 0 then.

The draw in between has to blend. On an Apple GPU an opaque draw without a record drops what earlier fragments of the pixel wrote
into the record (hidden surface removal), so no application can rely on it.

Measured on an M5 Pro, macOS 27.2: PASS with 1 and 4 samples, 0 of 14,000,000 pixels wrong.

`maps-on-tablet.sh` is the same question with Maps itself, on the tablet: satellite, hybrid and the globe, three pictures, and the
number of command buffers the driver failed in Maps.

Measured on this Mac with its own VectorKit (MKMapSnapshotter) and the Direct device over the fake kernel, which runs no shaders:
satellite, hybrid, both in 3D and the globe use passes with an imageblock sample length of 32, and all command buffers complete.
