Unofficial NeurIPS 2026 talk template
=====================================

Made by the Quantitative Research Society for its NeurIPS 2026 attendee guide:
https://qrsntu.org/service/neurips26/oral/

This is not an official NeurIPS template and QRS is not affiliated with NeurIPS. It follows what NeurIPS and its
conference platform publish, read on 5 November 2026:
  - projectors are 16:9 with HDMI input; bring your own adapter and laser pointer
    https://neurips.cc/FAQ/AudioVisualProjectorConnection
  - slides with little text, large fonts, bold for emphasis, dark text on cream, colour never the only signal
    https://neurips.cc/Conferences/2026/MainTrackHandbook
  - a title slide naming the paper and you, or a QR code to the paper page: SlidesLive uses the opening slide
    to match the recording to the paper; slides uploaded as a PDF of at most 10 MB
    https://wiki.eventhosts.cc/en/reference/physical-presenter-instructions

  talk.tex                    the example talk, 9 slides
  beamerthemeneurips26.sty    the beamer theme

How to use
----------
1. Upload this zip to Overleaf (New project > Upload project), or compile locally with pdflatex.
2. Fill in \title, \author, \institute, \session, \paperid and \paperurl in talk.tex. The QR code links to \paperurl,
   your paper's page on neurips.cc (find it on neurips.cc/MyStuff).
3. Replace each \placeholder with \includegraphics[height=...]{your-figure}.
4. Change the colours at the top of beamerthemeneurips26.sty if you like.
5. Upload the PDF at https://neurips.cc/SlidesUpload, and bring the same file on your laptop.

NeurIPS has not published 2026 talk lengths. Check your session on neurips.cc and plan about one slide a minute.

Licence: MIT. Use and change these files freely.
