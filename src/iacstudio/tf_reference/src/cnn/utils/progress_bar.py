import sys
import time


class SimpleProgressBar:
    def __init__(self, name="", total=100, step=0, length=100, training=False):
        self._name = name
        self._length = length
        self._total = total
        self._step = step
        self._start_time = time.time()
        self._val_loss = 0.
        self._global_loss = 0.
        self._step_loss = 0.
        self._dice_coef = 0.
        self._precision = 0.
        self._specificity = 0.
        self._sensitivity = 0.
        self._training = training
        self._print_bar()

    def _print_bar(self):
        blocks = int(round((self._step / self._total) * self._length))
        if self._training:
            text = "\r{0:<20}: [{1}] {2:.2f}% global loss:{3:.4f}, step loss:{4:.4f}, dice coef: {5:.4f}," \
                   " precision: {6:.4f}, specificity: {7:.4f}, sensitivity: {8:.4f}".format(
                    self._name,
                    "#" * blocks + "-" * (self._length - blocks),
                    (self._step / self._total) * 100,
                    self._global_loss,
                    self._step_loss,
                    self._dice_coef,
                    self._precision,
                    self._specificity,
                    self._sensitivity)
        else:
            text = "\r{0:<20}: [{1}] {2:.2f}%".format(
                self._name,
                "#" * blocks + "-" * (self._length - blocks),
                (self._step / self._total) * 100
            )
        sys.stdout.write(text)
        sys.stdout.flush()

    def update_losses(self, global_loss, step_loss, dice_coef, precision, specificity, sensitivity):
        self._global_loss = global_loss
        self._step_loss = step_loss
        self._dice_coef = dice_coef
        self._precision = precision
        self._specificity = specificity
        self._sensitivity = sensitivity

    def update_val_loss(self, val_loss):
        self._val_loss = val_loss

    def update_step(self, step):
        self._step = step
        self._print_bar()

    def next(self):
        self._step += 1
        self._print_bar()

    def end(self, is_search_step=True, num_search_epochs=0, max_search_epochs=100):
        elapsed_time = time.time() - self._start_time
        hours, rem = divmod(elapsed_time, 3600)
        minutes, seconds = divmod(rem, 60)
        print(" val loss: {:.4f} | Search epoch: {} {}/{}|Task completed in: {:0>2}:{:0>2}:{:05.2f}.".format(
            self._val_loss, is_search_step, num_search_epochs, max_search_epochs, int(hours), int(minutes), seconds)
        )

    def _print_simple_bar(self):
        blocks = int(round((self._step / self._total) * self._length))
        text = "\r{0:<20}: [{1}] {2:.2f}%".format(
            self._name,
            "#" * blocks + "-" * (self._length - blocks),
            (self._step / self._total) * 100
        )
        sys.stdout.write(text)
        sys.stdout.flush()

    def next_simple(self):
        self._step += 1
        self._print_simple_bar()

    def end_simple(self, is_search_step=True, dice_coef=0.0, val_dice_coef=0.0, test_dice_coef=0.0, steps_per_epoch=0):
        elapsed_time = time.time() - self._start_time
        hours, rem = divmod(elapsed_time, 3600)
        minutes, seconds = divmod(rem, 60)
        print(" | Steps per epoch: {} Train Dice: {:0.3f} Val Dice: {:0.3f} Test Dice: {:0.3f} Search epoch: {} | Task completed in: {:0>2}:{:0>2}:{:05.2f}.".format(
            steps_per_epoch, dice_coef, val_dice_coef, test_dice_coef, is_search_step, int(hours), int(minutes), seconds)
        )
