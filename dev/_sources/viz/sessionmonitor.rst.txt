.. _viz-sessionmonitor:

SessionMonitor
==============

The session in a web browser, read-only: progress, each feature with its threshold, channels and notes. For an operator outside the shielded room, on any computer or tablet.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         A page the session serves itself, with nothing to install on the
         computer that reads it. It shows what the operator panel shows, and
         changes nothing: the session runs on whatever happens to the page.
       </p>
       <div class="viz-feature-grid">
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Status</strong>: waiting, running, paused or ended, and the run's clock</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Each feature</strong>: its value, threshold and reward rate, and its last 120 windows</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Condition</strong>, windows, markers and the share of artifact windows</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Channels</strong> flat or noisy in the latest window</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>The operator's marks and notes</strong>, from the operator panel</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Read-only</strong>, with an optional token; the state as JSON at <code>/state</code></span>
         </div>
       </div>
       <div class="viz-media-wrap">
         <video autoplay muted loop playsinline>
           <source src="https://mne-rt-org.github.io/mne-rt/_media/SessionMonitor-1.4.mp4" type="video/mp4">
         </video>
       </div>
     </div>
   </div>

.. code-block:: python

   import secrets

   from mne_rt.viz import SessionMonitor

   token = secrets.token_urlsafe(16)
   with SessionMonitor(8765, host="0.0.0.0", token=token) as monitor:
       print(f"{monitor.page_url}?token={token}")  # open it on the other computer
       nf.record_main(duration=600, modality="sensor_power", outputs=[monitor])

Or ``mne-rt run ... --monitor 8765 --monitor-host 0.0.0.0 --monitor-token "$TOKEN"``,
then open ``http://<this computer>:8765/?token=...``. With the default host,
``127.0.0.1``, the page is on this computer only. The page and the state are
sent unencrypted: on a network others share, anyone who sees the traffic can
read them, token or not.

See :class:`mne_rt.viz.SessionMonitor` for the full API reference.
