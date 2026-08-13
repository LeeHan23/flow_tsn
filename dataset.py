import torch.utils.data as data
from PIL import Image
import os
import os.path
import numpy as np
from numpy.random import randint

class VideoRecord(object):
    def __init__(self, row):
        self._data = row

    @property
    def path(self):
        return self._data[0]

    @property
    def num_frames(self):
        return int(self._data[1])

    @property
    def label(self):
        return int(self._data[2])

    @property
    def fps(self):
        # Optional 4th column (see extract_mimic_frames.py), populated when
        # CineRate/FrameTime DICOM metadata was available at extraction time.
        # Not consumed by training/eval yet -- present for future fps-aware
        # flow-bound work; existing 3-column list files just return None.
        if len(self._data) > 3 and self._data[3] not in ('', 'unknown'):
            return float(self._data[3])
        return None


class TSNDataSet(data.Dataset):
    def __init__(self, root_path, list_file,
                 num_segments=3, new_length=1, modality='Flow',
                 image_tmpl='img_{:05d}.jpg', transform=None,
                 force_grayscale=False, random_shift=True, test_mode=False,
                 flow_root_path=None):

        self.root_path = root_path
        self.list_file = list_file
        self.num_segments = num_segments
        self.new_length = new_length
        self.modality = modality
        self.image_tmpl = image_tmpl
        self.transform = transform
        self.random_shift = random_shift
        self.test_mode = test_mode

        if self.modality == 'RGBDiff':
            self.new_length += 1 # Diff needs one more image to calculate diff
            
        # --- NEW LOGIC FOR FLOW ---
        if self.modality == 'Flow':
            if flow_root_path is not None:
                self.root_path = flow_root_path
            elif 'mimic_frames' in self.root_path:
                # Fallback only: infers the flow root by string substitution when
                # the caller didn't pass one explicitly. Fragile if the frames
                # folder isn't literally named "mimic_frames" -- pass
                # flow_root_path explicitly for any non-MIMIC dataset layout.
                self.root_path = self.root_path.replace('mimic_frames', 'mimic_flow')
            # Override template to match flow_x_00001.jpg
            self.image_tmpl = 'flow_{}_{:05d}.jpg'

        self._parse_list()

    # Diagnostic counters for _load_image's flow-boundary fallback below: a
    # FileNotFoundError at idx == num_frames is the expected end-of-sequence
    # case (flow only exists up to N-1 frames), but a fallback anywhere else
    # indicates a missing/corrupt mid-sequence flow file being silently
    # papered over. Not reset automatically -- inspect after a full pass over
    # a list file to check whether unexpected fallbacks are actually occurring.
    _flow_fallback_counts = {'boundary': 0, 'unexpected': 0}

    def _load_image(self, directory, idx, num_frames=None):
        if self.modality == 'RGB' or self.modality == 'RGBDiff':
            return [Image.open(os.path.join(self.root_path, directory, self.image_tmpl.format(idx))).convert('RGB')]
        elif self.modality == 'Flow':
            # --- ADDED ROOT PATH AND SAFE BOUNDARY LOADING ---
            try:
                x_img = Image.open(os.path.join(self.root_path, directory, self.image_tmpl.format('x', idx))).convert('L')
                y_img = Image.open(os.path.join(self.root_path, directory, self.image_tmpl.format('y', idx))).convert('L')
            except FileNotFoundError:
                # Flow only exists up to N-1 frames. If we hit the boundary, safely duplicate the previous frame
                is_boundary = num_frames is not None and idx >= num_frames
                TSNDataSet._flow_fallback_counts['boundary' if is_boundary else 'unexpected'] += 1
                if not is_boundary:
                    print(f"[dataset.py] WARNING: flow fallback at non-boundary frame "
                          f"{idx} in {directory} (num_frames={num_frames}) -- likely a "
                          f"missing/corrupt flow file, not just the expected sequence end.")
                x_img = Image.open(os.path.join(self.root_path, directory, self.image_tmpl.format('x', max(1, idx-1)))).convert('L')
                y_img = Image.open(os.path.join(self.root_path, directory, self.image_tmpl.format('y', max(1, idx-1)))).convert('L')

            return [x_img, y_img]

    def _parse_list(self):
        video_list = []
        with open(self.list_file) as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                parts = line.strip().split(' ')
                if len(parts) < 3:
                    raise ValueError(
                        f"{self.list_file}:{line_num}: expected at least 3 whitespace-"
                        f"separated fields (path num_frames label[ fps]), got "
                        f"{len(parts)}: {line!r}")
                video_list.append(VideoRecord(parts))
        self.video_list = video_list

    def _sample_indices(self, record):
        """
        :param record: VideoRecord
        :return: list
        """
        average_duration = (record.num_frames - self.new_length + 1) // self.num_segments
        if average_duration > 0:
            offsets = np.multiply(list(range(self.num_segments)), average_duration) + randint(average_duration, size=self.num_segments)
        elif record.num_frames > self.num_segments:
            offsets = np.sort(randint(record.num_frames - self.new_length + 1, size=self.num_segments))
        else:
            offsets = np.zeros((self.num_segments,))
        return offsets + 1

    def _get_val_indices(self, record):
        if record.num_frames > self.num_segments + self.new_length - 1:
            tick = (record.num_frames - self.new_length + 1) / float(self.num_segments)
            offsets = np.array([int(tick / 2.0 + tick * x) for x in range(self.num_segments)])
        else:
            offsets = np.zeros((self.num_segments,))
        return offsets + 1

    def _get_test_indices(self, record):
        tick = (record.num_frames - self.new_length + 1) / float(self.num_segments)
        offsets = np.array([int(tick / 2.0 + tick * x) for x in range(self.num_segments)])
        return offsets + 1

    def __getitem__(self, index):
        record = self.video_list[index]

        if not self.test_mode:
            segment_indices = self._sample_indices(record) if self.random_shift else self._get_val_indices(record)
        else:
            segment_indices = self._get_test_indices(record)

        return self.get(record, segment_indices)

    def get(self, record, indices):
        images = list()
        for seg_ind in indices:
            p = int(seg_ind)
            for i in range(self.new_length):
                seg_imgs = self._load_image(record.path, p, num_frames=record.num_frames)
                images.extend(seg_imgs)
                if p < record.num_frames:
                    p += 1

        process_data = self.transform(images)
        return process_data, record.label

    def __len__(self):
        return len(self.video_list)
