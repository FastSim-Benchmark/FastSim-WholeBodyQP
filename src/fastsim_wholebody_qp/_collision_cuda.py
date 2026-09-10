"""Float64 CUDA kernels for collision math; exact witnesses come from Coal."""

import numpy as np
import warp as wp


@wp.kernel
def _bounds(
    s: wp.array2d(dtype=wp.float64),
    pairs: wp.array2d(dtype=wp.int32),
    out: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    a, b = pairs[i, 0], pairs[i, 1]
    x, y, z = s[a, 0] - s[b, 0], s[a, 1] - s[b, 1], s[a, 2] - s[b, 2]
    out[i] = wp.sqrt(x * x + y * y + z * z) - s[a, 3] - s[b, 3]


@wp.kernel
def _rows(
    j: wp.array3d(dtype=wp.float64),
    pairs: wp.array2d(dtype=wp.int32),
    offsets: wp.array2d(dtype=wp.float64),
    normals: wp.array2d(dtype=wp.float64),
    out: wp.array2d(dtype=wp.float64),
):
    i, c = wp.tid()
    a, b = pairs[i, 0], pairs[i, 1]
    nx, ny, nz = normals[i, 0], normals[i, 1], normals[i, 2]
    x, y, z = offsets[i, 0], offsets[i, 1], offsets[i, 2]
    u, v, w = offsets[i, 3], offsets[i, 4], offsets[i, 5]
    out[i, c] = (
        nx * (j[a, 0, c] - j[b, 0, c])
        + ny * (j[a, 1, c] - j[b, 1, c])
        + nz * (j[a, 2, c] - j[b, 2, c])
        + (y * nz - z * ny) * j[a, 3, c]
        + (z * nx - x * nz) * j[a, 4, c]
        + (x * ny - y * nx) * j[a, 5, c]
        - (v * nz - w * ny) * j[b, 3, c]
        - (w * nx - u * nz) * j[b, 4, c]
        - (u * ny - v * nx) * j[b, 5, c]
    )


class CudaCollisionMath:
    """One owner, stream and reusable bounded buffers per numerical backend."""

    def __init__(self, device=None):
        if not wp.is_cuda_available():
            raise RuntimeError("geometry_backend=cuda requires a CUDA device and Warp")
        try:
            self.device = wp.get_device("cuda" if device is None else device)
        except (ValueError, RuntimeError) as error:
            raise RuntimeError(
                f"Requested CUDA geometry device is unavailable: {device}"
            ) from error
        if not self.device.is_cuda:
            raise ValueError("CUDA collision math requires a CUDA device")
        self.stream = wp.Stream(self.device)
        self.buffers = {}
        self.closed = False
        # Compile before the first control step, outside steady-state timings.
        wp.load_module(device=self.device, module=__name__)

    def _buffer(self, key, shape, dtype):
        if self.closed:
            raise RuntimeError("CUDA collision math is closed")
        shape = tuple(shape)
        current = self.buffers.get(key)
        if (
            current is None
            or current[0].shape[0] < shape[0]
            or current[0].shape[1:] != shape[1:]
        ):
            capacity = max(16, 1 << (shape[0] - 1).bit_length())
            allocated = (capacity, *shape[1:])
            current = (
                wp.empty(allocated, dtype=dtype, device="cpu", pinned=True),
                wp.empty(allocated, dtype=dtype, device=self.device),
            )
            self.buffers[key] = current
        return current

    def _upload(self, key, values, dtype):
        host, gpu = self._buffer(key, values.shape, dtype)
        host.numpy()[: len(values)] = values
        wp.copy(gpu, host, count=values.size, stream=self.stream)
        return gpu

    def _result(self, key, shape):
        return self._buffer(key, shape, wp.float64)

    def _download(self, host, gpu, shape):
        wp.copy(host, gpu, count=int(np.prod(shape)), stream=self.stream)
        wp.synchronize_stream(self.stream)
        return host.numpy()[: shape[0]].copy()

    def lower_bounds(self, spheres, pairs):
        if not len(pairs):
            return np.empty(0)
        s = self._upload("spheres", spheres, wp.float64)
        p = self._upload("bound_pairs", pairs, wp.int32)
        host, out = self._result("bounds", (len(pairs),))
        wp.launch(
            _bounds,
            len(pairs),
            inputs=[s, p, out],
            device=self.device,
            stream=self.stream,
        )
        return self._download(host, out, (len(pairs),))

    def rows(self, jacobians, frame_pairs, offsets, normals):
        shape = (len(frame_pairs), jacobians.shape[2])
        if not shape[0]:
            return np.empty(shape)
        j = self._upload("jacobians", jacobians, wp.float64)
        p = self._upload("frame_pairs", frame_pairs, wp.int32)
        o = self._upload("offsets", offsets, wp.float64)
        n = self._upload("normals", normals, wp.float64)
        host, out = self._result("rows", shape)
        wp.launch(
            _rows,
            shape,
            inputs=[j, p, o, n, out],
            device=self.device,
            stream=self.stream,
        )
        return self._download(host, out, shape)

    def close(self):
        if not self.closed:
            wp.synchronize_stream(self.stream)
            self.buffers.clear()
            self.closed = True
