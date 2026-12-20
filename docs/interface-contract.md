# Dashboard design contract

The primary user is a researcher with a classification audit open. The first question is where elevated error replicated, followed by which examples to inspect or label. The hierarchy is the active dataset and model, confirmation metrics, paired views of feature geometry and uncertainty, then exact evidence and example IDs. The main action opens a slice and its representative errors. A secondary action exports the report.

Use a quiet light or dark desktop workbench with a narrow navigation column, aligned numeric labels, thin neutral rules, and distinct blue-green and orange marks. Borrow the dot-and-interval convention of scientific forest plots. A broken-ring mark with an offset point echoes the highlighted sample in the projection. The Waterbirds study had a large overall/worst gap and several inconclusive regions, so keep both numbers visible and show every interval including insufficient evidence. Report membership, confidence and error separately. The projection must carry a distortion warning, a keyboard alternative to clicking points and a link to the source record.

Target 1440x900 desktop and 390x844 touch layouts. Keep a single content hierarchy and collapse navigation on narrow screens. Tables scroll within their region. Show project and run selection, independent confirmation counts, error status with text and marks, accessible focus, labeled forms, native dialogs, reduced-motion behavior and an offline font stack. No user media or scripts from remote origins. Test interactions against the actual local server.

|State|Trigger|Evidence / next action|
|---|---|---|
|Loading|Run import, audit computation, queue submission or report fetch|Live progress text, preserve context, prevent duplicate submission|
|Empty|No runs or no matching records|Offer a local import, clearly synthetic demo, or filter reset|
|Error|Malformed data, mismatched runs or unavailable service|Specific recovery text and retry or return to current run|
|Partial|No pool, uncalibrated model, absent input or unsupported region|Explain missing information and show remaining observations|
|Success|Validated job, selected cohort or queue generated|Open the result, inspect a row, download the queue|
|Permission|Single-user loopback application has no account-level permission states|Cross-origin writes are refused at the API boundary. No elevation workflow|
