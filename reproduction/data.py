"""Decimal addition tasks for the TSCL reproduction (Matiisen et al. 2017, Sec 4.1.1 and Appendix C).

Task i (i = 1..max_digits) is the addition of two numbers with up to i digits: each number is a string
of i random digits (leading zeros allowed), so it is uniform on [0, 10^i). This is how the authors'
code (`addition_rnn_model.py`, `generate_data`) draws problems.

Encoding, as in the Keras `addition_rnn` example the authors built on:
  query  "a+b" padded with spaces to 2 * max_digits + 1 characters, then reversed (invert=True)
  answer str(a + b) padded with spaces to max_digits + 1 characters (not reversed)
Characters are indices into CHARS. The model reads them one-hot.

There is no fixed training set: every batch is freshly generated, so the Student never sees the same
problem distribution twice. The validation set is one fixed sample from the uniform mix of all tasks.

Shapes: B = number of problems, Q = query length (2 * max_digits + 1), A = answer length (max_digits + 1).
"""
import torch

CHARS = sorted("0123456789+ ")        # [' ', '+', '0', ..., '9'], the authors' CharacterTable order
SPACE = CHARS.index(" ")
PLUS = CHARS.index("+")
ZERO = CHARS.index("0")
NUM_CHARS = len(CHARS)


def query_length(max_digits):
    return 2 * max_digits + 1


def answer_length(max_digits):
    return max_digits + 1


def number_to_chars(values, width):
    """Decimal strings of non-negative integers, left-aligned and padded with spaces (like str(v).ljust(width)).
    values: (B,) int64 -> chars: (B, width) int64 character indices, lengths: (B,) int64 number of digits."""
    # 10^18 is the largest power of ten in int64, which covers every sum up to max_digits = 17.
    powers_of_ten = 10 ** torch.arange(min(width, 19), device=values.device)             # (P,)
    lengths = 1 + (values.unsqueeze(1) >= powers_of_ten[1:]).sum(dim=1)                  # (B,)  0 has 1 digit
    positions = torch.arange(width, device=values.device)                                # (width,)
    power = lengths.unsqueeze(1) - 1 - positions                                         # (B, width) power of ten of each position
    digits = values.unsqueeze(1) // powers_of_ten[power.clamp(min=0)] % 10               # (B, width)
    chars = torch.where(power >= 0, ZERO + digits, torch.full_like(digits, SPACE))       # (B, width)
    return chars, lengths


def make_problems(task_ids, max_digits, generator, invert=True):
    """Random addition problems, one per entry of task_ids.
    task_ids: (B,) int64 in [0, max_digits); task_id k means numbers with up to k + 1 digits.
    Returns query: (B, Q) and answer: (B, A), both int64 character indices."""
    device = task_ids.device
    batch_size = task_ids.shape[0]
    num_digits = task_ids + 1                                                            # (B,)
    digit_position = torch.arange(max_digits, device=device)                             # (max_digits,)
    powers_of_ten = 10 ** digit_position                                                 # (max_digits,)
    used = digit_position < num_digits.unsqueeze(1)                                      # (B, max_digits) bool

    def random_numbers():
        digits = torch.randint(0, 10, (batch_size, max_digits), generator=generator, device=device)  # (B, max_digits)
        return (digits * used * powers_of_ten).sum(dim=1)                                # (B,)

    first, second = random_numbers(), random_numbers()

    # Query string "a+b" followed by spaces: positions [0, len_a) are a, then '+', then b, then spaces.
    width = query_length(max_digits)
    first_chars, first_lengths = number_to_chars(first, width)                           # (B, Q), (B,)
    second_chars, _ = number_to_chars(second, width)                                     # (B, Q)
    positions = torch.arange(width, device=device).expand(batch_size, width)             # (B, Q)
    second_position = (positions - first_lengths.unsqueeze(1) - 1).clamp(min=0)          # (B, Q) index into b's chars
    query = torch.where(positions < first_lengths.unsqueeze(1), first_chars,
                        torch.where(positions == first_lengths.unsqueeze(1), PLUS,
                                    second_chars.gather(1, second_position)))            # (B, Q), b's own padding gives the trailing spaces
    if invert:
        query = query.flip(dims=[1])

    answer, _ = number_to_chars(first + second, answer_length(max_digits))               # (B, A)
    return query, answer


def decode(chars):
    """(L,) character indices -> string, for printing examples."""
    return "".join(CHARS[index] for index in chars.tolist())


def sample_task_ids(task_probs, batch_size, generator):
    """Draw the task of each example from the Teacher's distribution (the batch POMDP action).
    task_probs: (N,) float tensor -> (B,) int64."""
    return torch.multinomial(task_probs, batch_size, replacement=True, generator=generator)
