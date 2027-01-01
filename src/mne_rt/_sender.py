"""The interface record_main sends each window's feedback values through."""

from __future__ import annotations

from typing import Sequence


class FeedbackSender:
    """Base class for where :meth:`~mne_rt.RTStream.record_main` sends feedback.

    :meth:`~mne_rt.RTStream.record_main` calls :meth:`send_all` once per window
    with every value it feeds back, and the caller closes the sender after the
    session. :class:`~mne_rt.OSCSender` and :class:`~mne_rt.LSLSender` are
    subclasses; a new transport (a serial port, a websocket, a game engine's
    API) subclasses it too and implements :meth:`send_all`, then goes in
    ``record_main(outputs=[...])`` beside them.

    ``send_all`` runs on the acquisition thread, once per window: it should
    return quickly and never block. It gets a new list of names each time. An
    exception it raises is logged once per sender and the session goes on
    without that sender's windows.

    Attributes
    ----------
    address_safe_names : bool
        Class attribute, ``False`` by default: ``send_all`` gets the modality
        names as they are (``"sensor_power@alpha"``). ``True``, as on
        :class:`~mne_rt.OSCSender`, gives the names made safe for an OSC
        address (``"sensor_power_alpha"``), and ``record_main`` refuses a
        session where two of them collide.

    Examples
    --------
    A sender that prints each window's values::

        class PrintSender(mne_rt.FeedbackSender):
            def send_all(self, modalities, values):
                print(dict(zip(modalities, values)))

        nf.record_main(duration=60, modality="sensor_power", outputs=[PrintSender()])

    .. versionadded:: 1.4.0
    """

    address_safe_names: bool = False

    def send(self, modality: str, value: float) -> None:
        """Send one value.

        Parameters
        ----------
        modality : str
            The modality's name (e.g. ``"sensor_power"``).
        value : float
            Its value for this window; ``send_all([modality], [value])``.
        """
        self.send_all([modality], [value])

    def send_all(self, modalities: Sequence[str], values: Sequence[float]) -> None:
        """Send one window's values.

        Parameters
        ----------
        modalities : sequence of str
            The modalities' names, in order.
        values : sequence of float
            Their values for this window, as many as ``modalities``.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement send_all().")

    def close(self) -> None:
        """Release what the sender holds (a socket, an outlet); nothing by default."""

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        self.close()


def _check_lengths(modalities: Sequence[str], values: Sequence[float]) -> None:
    if len(modalities) != len(values):
        raise ValueError(
            f"modalities and values must have the same length; "
            f"got {len(modalities)} and {len(values)}."
        )
