function out = spectrum(image)
assert(ismatrix(image), 'Use single-frame mode');
out = log1p(abs(fftshift(fft2(double(image)))));
end
