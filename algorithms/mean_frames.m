function out = mean_frames(image)
% image is H x W x N (oldest first), original sensor values.
out = mean(single(image), 3);
end
