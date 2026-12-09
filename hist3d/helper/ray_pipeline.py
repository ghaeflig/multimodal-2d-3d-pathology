import os
import sys
import time
from abc import ABC, abstractmethod
from datetime import datetime

import ray


class RayPipelineScript(ABC):
    """
    Base class for Ray-parallelized pipeline scripts.
    Subclasses must implement `get_log_dir`, `run_sample`, and `build_dataset`.
    """

    def __init__(self, args):
        self.args = args
        self.reload_dataset_inside_func = False
        self.dataset = None

    @abstractmethod
    def build_dataset(self):
        """Build and return the dataset. Sets self.dataset and self.reload_dataset_inside_func."""
        pass

    @abstractmethod
    def run_sample(self, sample, index_data):
        """Core logic to run on a single sample. Called inside the Ray remote function."""
        pass

    @abstractmethod
    def get_log_dir(self, sample):
        """Return the directory where the log file for this sample should be saved."""
        pass

    def get_dataset_for_worker(self):
        """Override to reload dataset inside the Ray worker if needed."""
        return None

    def process_sample_inner(self, index_data, dataset, skip_lsfm=False):
        """
        Wraps run_sample with log file redirection and timing.
        Called inside the Ray remote function.
        """
        start_time = time.time()

        if self.reload_dataset_inside_func or dataset is None:
            dataset = self.get_dataset_for_worker()

        print("Sample {}/{}".format(index_data + 1, len(dataset)))
        sample = dataset.get_data_from_index(index=index_data, skip_lsfm=skip_lsfm)

        logger_version = datetime.now().strftime("%Y%m%d-%H%M%S")
        saving_dir = self.get_log_dir(sample)
        os.makedirs(saving_dir, exist_ok=True)

        original_stdout = sys.stdout
        original_stderr = sys.stderr
        log_file = open(os.path.join(saving_dir, "{}.log".format(logger_version)), "w", buffering=1)

        try:
            sys.stdout = log_file
            sys.stderr = log_file

            self.run_sample(sample, index_data)

            end_time = time.time()
            print("Sample {}/{} done in {:.2f} seconds".format(index_data + 1, len(dataset), end_time - start_time))

        except Exception as e:
            import traceback

            print(f"ERROR in sample {index_data}: {e}")
            traceback.print_exc()
            log_file.flush()

            sys.stdout = original_stdout
            sys.stderr = original_stderr

            raise
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            log_file.flush()
            log_file.close()

        return index_data

    def run(self):
        """Main entry point: builds dataset, initializes Ray, dispatches tasks, collects results."""
        self.build_dataset()

        if hasattr(self.args, "gpus"):
            ray.init(num_gpus=self.args.gpus)
        elif hasattr(self.args, "num_cpus"):
            ray.init(num_cpus=self.args.num_cpus)
        else:
            ray.init()

        futures = self._dispatch(self.dataset if not self.reload_dataset_inside_func else None)

        completed = []
        failed = []

        for i, future in enumerate(futures):
            try:
                result = ray.get(future)
                completed.append(result)
                print(f"Completed sample {result + 1}/{len(self.dataset)}")
            except Exception as e:
                failed.append(i)
                print(f"Failed sample {i + 1}/{len(self.dataset)}: {e}")

        print(f"\nSummary: {len(completed)} completed, {len(failed)} failed")
        if failed:
            print(f"Failed samples: {failed}")
        self.after_all_samples()

    def after_all_samples(self):
        """Run once every sample is done, failed ones included, in the driver: e.g. gather per-sample results.
        Does nothing by default."""
        pass

    @abstractmethod
    def _dispatch(self, dataset):
        """Return a list of Ray futures. Implemented by subclasses to call their @ray.remote function."""
        pass
