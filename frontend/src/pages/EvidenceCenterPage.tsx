import { useCallback, useEffect, useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileText,
  History,
  Search,
  ShieldCheck,
  X,
  XCircle,
  ZoomIn,
} from 'lucide-react';
import { apiClient } from '../services/api';
import { useAuth } from '../context/AuthContext';
import type { EvidencePackageDetailRead, IncidentReportRead } from '../types/traffic';

const STATUS_BADGE: Record<string, string> = {
  pending: 'bg-amber-50 text-amber-700 border-amber-200',
  verified: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  approved: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  rejected: 'bg-red-50 text-red-700 border-red-200',
  insufficient_evidence: 'bg-slate-100 text-slate-700 border-slate-300',
};

export function EvidenceCenterPage() {
  const { hasRole } = useAuth();
  const canReview = hasRole('admin', 'reviewer');
  const [searchParams] = useSearchParams();
  const initialViolationId = Number(searchParams.get('violation_id') || 0);

  const [items, setItems] = useState<EvidencePackageDetailRead[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedId, setSelectedId] = useState<number | null>(
    initialViolationId > 0 ? initialViolationId : null
  );

  // Filters
  const [violationType, setViolationType] = useState('');
  const [reviewStatus, setReviewStatus] = useState('');
  const [searchText, setSearchText] = useState('');

  // Reviewer Decision form state
  const [correctedPlate, setCorrectedPlate] = useState('');
  const [comments, setComments] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [actionMessage, setActionMessage] = useState<string | null>(null);

  // Modals
  const [zoomImage, setZoomImage] = useState<{ url: string; label: string } | null>(null);
  const [reportModal, setReportModal] = useState<IncidentReportRead | null>(null);
  const [filmstripIdx, setFilmstripIdx] = useState<number>(0);
  const [exportMsg, setExportMsg] = useState<string | null>(null);

  const loadCatalog = useCallback(async () => {
    setLoading(true);
    try {
      const res = await apiClient.getEvidenceCatalog({
        violation_type: violationType || undefined,
        review_status: reviewStatus || undefined,
        limit: 100,
      });
      setItems(res.items);
      if (res.items.length > 0) {
        setSelectedId((prev) => {
          if (prev && res.items.some((x) => x.violation_id === prev)) return prev;
          return res.items[0].violation_id;
        });
      } else {
        setSelectedId(null);
      }
    } catch {
      setItems([]);
    } finally {
      setLoading(false);
    }
  }, [violationType, reviewStatus]);

  useEffect(() => {
    loadCatalog();
  }, [loadCatalog]);

  const filteredItems = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (item) =>
        item.violation_code.toLowerCase().includes(q) ||
        (item.registration_number || '').toLowerCase().includes(q) ||
        (item.track_code || '').toLowerCase().includes(q) ||
        (item.camera_code || '').toLowerCase().includes(q)
    );
  }, [items, searchText]);

  const selected = useMemo(
    () => filteredItems.find((x) => x.violation_id === selectedId) ?? filteredItems[0] ?? null,
    [filteredItems, selectedId]
  );

  useEffect(() => {
    if (selected) {
      setCorrectedPlate(selected.registration_number || '');
      setComments('');
      setActionMessage(null);
    }
  }, [selected?.violation_id]);

  const handleDecision = async (
    newStatus: 'verified' | 'rejected' | 'insufficient_evidence'
  ) => {
    if (!selected) return;
    setSubmitting(true);
    setActionMessage(null);
    try {
      await apiClient.submitReviewAction(selected.violation_id, {
        new_status: newStatus,
        corrected_plate: correctedPlate.trim() || undefined,
        comments: comments.trim() || undefined,
      });
      setActionMessage(`Status updated to ${newStatus.replace(/_/g, ' ')}.`);
      await loadCatalog();
    } catch (err) {
      setActionMessage(err instanceof Error ? err.message : 'Failed to submit review.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleOpenReport = async () => {
    if (!selected) return;
    try {
      const rep = await apiClient.getIncidentReport(selected.violation_id);
      setReportModal(rep);
    } catch {
      // ignore
    }
  };

  const videoClip = selected?.evidence_items.find((e) => e.evidence_type === 'video_clip');
  const filmstripFrames = useMemo(() => {
    if (!selected) return [];
    return selected.evidence_items
      .filter((e) => e.evidence_type === 'filmstrip_frame')
      .sort(
        (a, b) =>
          Number(a.metadata_json?.sequence_offset ?? 0) -
          Number(b.metadata_json?.sequence_offset ?? 0)
      );
  }, [selected]);
  const imageArtifacts = selected
    ? selected.evidence_items.filter(
        (e) => e.evidence_type !== 'video_clip' && e.evidence_type !== 'filmstrip_frame'
      )
    : [];

  useEffect(() => {
    setFilmstripIdx(Math.min(2, Math.max(0, filmstripFrames.length - 1)));
  }, [selected?.violation_id, filmstripFrames.length]);

  useEffect(() => {
    if (filmstripFrames.length === 0) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'ArrowLeft') setFilmstripIdx((i) => Math.max(0, i - 1));
      if (e.key === 'ArrowRight')
        setFilmstripIdx((i) => Math.min(filmstripFrames.length - 1, i + 1));
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [filmstripFrames.length]);

  const handleExportHardNegatives = async () => {
    setExportMsg(null);
    try {
      const res = await apiClient.exportHardNegatives();
      setExportMsg(`Exported ${res.total_exported} rejected crop(s) to ${res.output_dir}`);
    } catch (err) {
      setExportMsg(err instanceof Error ? err.message : 'Export failed');
    }
  };

  return (
    <div className="space-y-4">
      {/* Header & Filter Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-slate-900">Forensic Evidence Center</h1>
          <p className="text-xs text-slate-500">
            Audit violation evidence bundles, verify license plates, inspect 5s context clips, and export incident reports
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="h-3.5 w-3.5 text-slate-400 absolute left-2.5 top-2" />
            <input
              type="text"
              value={searchText}
              onChange={(e) => setSearchText(e.target.value)}
              placeholder="Search code, plate, track..."
              className="pl-8 pr-2.5 py-1.5 text-xs bg-white border border-slate-200 rounded text-slate-800 w-48"
            />
          </div>
          <select
            value={violationType}
            onChange={(e) => setViolationType(e.target.value)}
            className="text-xs bg-white border border-slate-200 rounded px-2.5 py-1.5 text-slate-700"
          >
            <option value="">All Violation Types</option>
            <option value="no_helmet">No Helmet</option>
            <option value="passenger_no_helmet">Passenger No Helmet</option>
            <option value="triple_riding">Triple Riding</option>
            <option value="no_seatbelt">No Seatbelt</option>
            <option value="overspeeding">Overspeeding</option>
            <option value="red_light_violation">Red Light Violation</option>
            <option value="wrong_way">Wrong Way</option>
            <option value="unsafe_weaving">Unsafe Weaving</option>
            <option value="watchlist_alert">Watchlist Alert</option>
          </select>
          <select
            value={reviewStatus}
            onChange={(e) => setReviewStatus(e.target.value)}
            className="text-xs bg-white border border-slate-200 rounded px-2.5 py-1.5 text-slate-700"
          >
            <option value="">All Review Statuses</option>
            <option value="pending">Pending</option>
            <option value="verified">Verified</option>
            <option value="rejected">Rejected</option>
            <option value="insufficient_evidence">Insufficient Evidence</option>
          </select>
          {canReview && (
            <button
              type="button"
              onClick={handleExportHardNegatives}
              className="px-2.5 py-1.5 text-xs font-medium rounded border border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
            >
              Export Rejected False Positives for Retraining
            </button>
          )}
        </div>
      </div>
      {exportMsg && (
        <div className="bg-emerald-50 border border-emerald-200 rounded px-3 py-2 text-xs font-mono text-emerald-800">
          {exportMsg}
        </div>
      )}

      {/* Split-Pane Workbench */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left Pane: Incident Queue */}
        <div className="lg:col-span-4 bg-white border border-slate-200 rounded-md overflow-hidden flex flex-col max-h-[780px]">
          <div className="px-3 py-2.5 border-b border-slate-200 bg-slate-50 flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-700 uppercase tracking-wide">
              Incident Queue ({filteredItems.length})
            </span>
          </div>
          <div className="overflow-y-auto divide-y divide-slate-100 flex-1">
            {loading ? (
              <div className="p-6 text-center text-xs text-slate-500">Loading evidence queue...</div>
            ) : filteredItems.length === 0 ? (
              <div className="p-6 text-center text-xs text-slate-500">
                No violation evidence packages match the current filters.
              </div>
            ) : (
              filteredItems.map((item) => {
                const isActive = selected?.violation_id === item.violation_id;
                return (
                  <button
                    key={item.violation_id}
                    onClick={() => setSelectedId(item.violation_id)}
                    className={`w-full text-left px-3 py-2.5 transition-colors ${
                      isActive ? 'bg-slate-900 text-white' : 'hover:bg-slate-50 text-slate-800'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-mono font-semibold">{item.violation_code}</span>
                      <span
                        className={`text-[10px] px-1.5 py-0.5 rounded border capitalize ${
                          isActive
                            ? 'bg-slate-800 text-slate-100 border-slate-700'
                            : STATUS_BADGE[item.review_status] || STATUS_BADGE.pending
                        }`}
                      >
                        {item.review_status.replace(/_/g, ' ')}
                      </span>
                    </div>
                    <div
                      className={`text-xs mt-1 capitalize ${
                        isActive ? 'text-slate-200' : 'text-slate-700'
                      }`}
                    >
                      {item.violation_type.replace(/_/g, ' ')} •{' '}
                      <span className="font-mono">{item.track_code || `TRK#${item.track_id}`}</span>
                    </div>
                    <div
                      className={`text-[11px] mt-0.5 flex items-center justify-between font-mono ${
                        isActive ? 'text-slate-400' : 'text-slate-500'
                      }`}
                    >
                      <span>{item.registration_number || 'UNREADABLE PLATE'}</span>
                      <span>{(item.confidence * 100).toFixed(0)}%</span>
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </div>

        {/* Right Pane: Forensic Evidence & Reviewer Decision */}
        <div className="lg:col-span-8 space-y-4">
          {!selected ? (
            <div className="bg-white border border-slate-200 rounded-md p-10 text-center text-xs text-slate-500">
              Select an incident from the queue to inspect its forensic evidence bundle.
            </div>
          ) : (
            <>
              {/* Summary Header + Export Buttons */}
              <div className="bg-white border border-slate-200 rounded-md p-4 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2">
                    <h2 className="text-base font-semibold text-slate-900 font-mono">
                      {selected.violation_code}
                    </h2>
                    <span
                      className={`text-[11px] px-2 py-0.5 rounded border capitalize font-medium ${
                        STATUS_BADGE[selected.review_status] || STATUS_BADGE.pending
                      }`}
                    >
                      {selected.review_status.replace(/_/g, ' ')}
                    </span>
                  </div>
                  <p className="text-xs text-slate-500 mt-0.5 font-mono">
                    {selected.intersection_code || 'INT'} / {selected.camera_code || `CAM#${selected.camera_id}`}{' '}
                    • Frame #{selected.frame_number} •{' '}
                    {new Date(selected.event_timestamp).toISOString()}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    onClick={handleOpenReport}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded border border-slate-200 text-slate-700 bg-white hover:bg-slate-50"
                  >
                    <FileText className="h-3.5 w-3.5" />
                    <span>Incident Report</span>
                  </button>
                  <a
                    href={apiClient.getExportZipUrl(selected.violation_id)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded bg-slate-900 text-white hover:bg-slate-800"
                  >
                    <Download className="h-3.5 w-3.5" />
                    <span>Export ZIP Bundle</span>
                  </a>
                </div>
              </div>

              {/* 5s Context Video Clip */}
              {videoClip?.image_url && (
                <div className="bg-white border border-slate-200 rounded-md p-3">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-xs font-semibold text-slate-700 uppercase tracking-wide">
                      Context Video Clip ({videoClip.clip_start_sec?.toFixed(1)}s –{' '}
                      {videoClip.clip_end_sec?.toFixed(1)}s)
                    </span>
                  </div>
                  <video
                    key={videoClip.image_url}
                    src={videoClip.image_url}
                    controls
                    className="w-full max-h-72 rounded bg-black border border-slate-200"
                  />
                </div>
              )}

              {/* 4-Card Image Evidence Grid */}
              <div className="bg-white border border-slate-200 rounded-md p-3">
                <div className="text-xs font-semibold text-slate-700 uppercase tracking-wide mb-2.5">
                  Captured Visual Evidence ({imageArtifacts.length})
                </div>
                {imageArtifacts.length === 0 ? (
                  <div className="p-4 text-xs text-slate-400 text-center">
                    No image artifacts recorded for this violation.
                  </div>
                ) : (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    {imageArtifacts.map((ev) => (
                      <div
                        key={ev.id}
                        className="border border-slate-200 rounded p-2 bg-slate-50 flex flex-col"
                      >
                        <div className="flex items-center justify-between mb-1.5">
                          <span className="text-[11px] font-semibold text-slate-700 uppercase">
                            {ev.evidence_type.replace(/_/g, ' ')}
                          </span>
                          {ev.image_url && (
                            <button
                              onClick={() =>
                                setZoomImage({
                                  url: ev.image_url!,
                                  label: `${selected.violation_code} — ${ev.evidence_type}`,
                                })
                              }
                              className="text-slate-500 hover:text-slate-800"
                              title="Zoom image"
                            >
                              <ZoomIn className="h-3.5 w-3.5" />
                            </button>
                          )}
                        </div>
                        {ev.image_url ? (
                          <img
                            src={ev.image_url}
                            alt={ev.evidence_type}
                            onClick={() =>
                              setZoomImage({
                                url: ev.image_url!,
                                label: `${selected.violation_code} — ${ev.evidence_type}`,
                              })
                            }
                            className="w-full h-44 object-contain bg-white rounded border border-slate-200 cursor-zoom-in"
                          />
                        ) : (
                          <div className="h-44 flex items-center justify-center text-xs text-slate-400 bg-white rounded border border-slate-200">
                            Artifact URL unavailable
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* 5-Frame Forensic Filmstrip Scrubber */}
              {filmstripFrames.length > 0 && (
                <div className="bg-white border border-slate-200 rounded-md p-3 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-700 uppercase tracking-wide">
                      5-Frame Forensic Filmstrip (Use ← / → Arrow Keys)
                    </span>
                    <span className="text-[11px] font-mono text-slate-500">
                      Frame #{filmstripFrames[filmstripIdx]?.frame_number ?? '-'}
                    </span>
                  </div>
                  {filmstripFrames[filmstripIdx]?.image_url && (
                    <img
                      src={filmstripFrames[filmstripIdx].image_url!}
                      alt="Filmstrip Frame"
                      className="w-full max-h-60 object-contain bg-slate-950 rounded border border-slate-200"
                    />
                  )}
                  <div className="grid grid-cols-5 gap-2">
                    {filmstripFrames.map((ff, idx) => {
                      const offset = Number(ff.metadata_json?.sequence_offset ?? idx - 2);
                      const label = offset === 0 ? 'Peak' : offset > 0 ? `t+${offset}` : `t${offset}`;
                      return (
                        <button
                          key={ff.id}
                          type="button"
                          onClick={() => setFilmstripIdx(idx)}
                          className={`border rounded p-1 text-center ${
                            idx === filmstripIdx
                              ? 'border-blue-600 ring-1 ring-blue-600 bg-blue-50'
                              : 'border-slate-200 hover:border-slate-400'
                          }`}
                        >
                          {ff.image_url && (
                            <img
                              src={ff.image_url}
                              alt={label}
                              className="w-full h-14 object-cover rounded"
                            />
                          )}
                          <div className="text-[10px] font-mono font-semibold text-slate-700 mt-0.5">
                            {label}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Human Reviewer Decision Panel */}
              <div className="bg-white border border-slate-200 rounded-md p-4 space-y-3">
                <div className="flex items-center gap-2 border-b border-slate-200 pb-2">
                  <ShieldCheck className="h-4 w-4 text-slate-700" />
                  <h3 className="text-xs font-semibold text-slate-800 uppercase tracking-wide">
                    Human Reviewer Decision & Plate Verification
                  </h3>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <div>
                    <label className="block text-[11px] font-medium text-slate-600 mb-1">
                      Verified / Corrected Plate Number
                    </label>
                    <input
                      type="text"
                      value={correctedPlate}
                      onChange={(e) => setCorrectedPlate(e.target.value.toUpperCase())}
                      placeholder="e.g. TN01AB1234"
                      className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-200 rounded text-slate-900 bg-white"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-slate-600 mb-1">
                      Reviewer Audit Comments
                    </label>
                    <input
                      type="text"
                      value={comments}
                      onChange={(e) => setComments(e.target.value)}
                      placeholder="Optional justification or observation notes..."
                      className="w-full px-2.5 py-1.5 text-xs border border-slate-200 rounded text-slate-900 bg-white"
                    />
                  </div>
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      disabled={submitting || !canReview}
                      title={!canReview ? 'Reviewer role required' : 'Verify Violation'}
                      onClick={() => handleDecision('verified')}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded bg-emerald-600 text-white hover:bg-emerald-700 disabled:opacity-50"
                    >
                      <CheckCircle2 className="h-3.5 w-3.5" />
                      <span>Verify Violation</span>
                    </button>
                    <button
                      disabled={submitting || !canReview}
                      title={!canReview ? 'Reviewer role required' : 'Reject Violation'}
                      onClick={() => handleDecision('rejected')}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded bg-red-600 text-white hover:bg-red-700 disabled:opacity-50"
                    >
                      <XCircle className="h-3.5 w-3.5" />
                      <span>Reject</span>
                    </button>
                    <button
                      disabled={submitting || !canReview}
                      title={!canReview ? 'Reviewer role required' : 'Mark Insufficient Evidence'}
                      onClick={() => handleDecision('insufficient_evidence')}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded border border-slate-300 text-slate-700 bg-white hover:bg-slate-50 disabled:opacity-50"
                    >
                      <AlertTriangle className="h-3.5 w-3.5" />
                      <span>Insufficient Evidence</span>
                    </button>
                  </div>
                  {actionMessage && (
                    <span className="text-xs font-medium text-emerald-700">{actionMessage}</span>
                  )}
                </div>
              </div>

              {/* Audit Trail */}
              <div className="bg-white border border-slate-200 rounded-md p-4">
                <div className="flex items-center gap-2 mb-2.5">
                  <History className="h-4 w-4 text-slate-600" />
                  <h3 className="text-xs font-semibold text-slate-800 uppercase tracking-wide">
                    Review Audit Trail ({selected.review_history.length})
                  </h3>
                </div>
                {selected.review_history.length === 0 ? (
                  <p className="text-xs text-slate-400">
                    No human review actions logged yet. Automated AI outputs remain pending until reviewed.
                  </p>
                ) : (
                  <div className="space-y-2">
                    {selected.review_history.map((rev) => (
                      <div
                        key={rev.id}
                        className="text-xs border border-slate-200 rounded p-2.5 bg-slate-50 flex flex-wrap items-center justify-between gap-2"
                      >
                        <div>
                          <span className="font-semibold text-slate-800">
                            {rev.reviewer_name || `Reviewer #${rev.reviewer_id}`}
                          </span>{' '}
                          changed status{' '}
                          <span className="font-mono text-slate-600">{rev.previous_status}</span> →{' '}
                          <span className="font-mono font-semibold text-slate-900">
                            {rev.new_status}
                          </span>
                          {rev.corrected_plate && (
                            <span className="ml-2 font-mono text-emerald-700">
                              [Plate: {rev.corrected_plate}]
                            </span>
                          )}
                          {rev.comments && (
                            <div className="text-slate-600 mt-0.5 italic">"{rev.comments}"</div>
                          )}
                        </div>
                        <span className="text-[11px] font-mono text-slate-500">
                          {new Date(rev.reviewed_at).toISOString()}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* 5-Frame Forensic Filmstrip Scrubber */}
              {filmstripFrames.length > 0 && (
                <div className="bg-white border border-slate-200 rounded-md p-3 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-700 uppercase tracking-wide">
                      5-Frame Forensic Filmstrip (Use ← / → Arrow Keys)
                    </span>
                    <span className="text-[11px] font-mono text-slate-500">
                      Frame #{filmstripFrames[filmstripIdx]?.frame_number ?? '-'}
                    </span>
                  </div>
                  {filmstripFrames[filmstripIdx]?.image_url && (
                    <img
                      src={filmstripFrames[filmstripIdx].image_url!}
                      alt="Filmstrip Frame"
                      className="w-full max-h-60 object-contain bg-slate-950 rounded border border-slate-200"
                    />
                  )}
                  <div className="grid grid-cols-5 gap-2">
                    {filmstripFrames.map((ff, idx) => {
                      const offset = Number(ff.metadata_json?.sequence_offset ?? idx - 2);
                      const label = offset === 0 ? 'Peak' : offset > 0 ? `t+${offset}` : `t${offset}`;
                      return (
                        <button
                          key={ff.id}
                          type="button"
                          onClick={() => setFilmstripIdx(idx)}
                          className={`border rounded p-1 text-center ${
                            idx === filmstripIdx
                              ? 'border-blue-600 ring-1 ring-blue-600 bg-blue-50'
                              : 'border-slate-200 hover:border-slate-400'
                          }`}
                        >
                          {ff.image_url && (
                            <img
                              src={ff.image_url}
                              alt={label}
                              className="w-full h-14 object-cover rounded"
                            />
                          )}
                          <div className="text-[10px] font-mono font-semibold text-slate-700 mt-0.5">
                            {label}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>

      {/* Image Zoom Modal */}
      {zoomImage && (
        <div
          className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4"
          onClick={() => setZoomImage(null)}
        >
          <div
            className="bg-white rounded-md max-w-4xl w-full p-3 space-y-2"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-slate-200 pb-2">
              <span className="text-xs font-semibold text-slate-800">{zoomImage.label}</span>
              <button
                onClick={() => setZoomImage(null)}
                className="p-1 rounded hover:bg-slate-100 text-slate-500"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <img
              src={zoomImage.url}
              alt={zoomImage.label}
              className="w-full max-h-[80vh] object-contain bg-slate-900 rounded"
            />
          </div>
        </div>
      )}

      {/* Incident Report Modal */}
      {reportModal && (
        <div
          className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center p-4"
          onClick={() => setReportModal(null)}
        >
          <div
            className="bg-white rounded-md max-w-3xl w-full max-h-[85vh] overflow-y-auto p-5 space-y-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-slate-200 pb-2">
              <span className="text-sm font-semibold text-slate-900">
                Official Incident Report — {reportModal.violation_code}
              </span>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => window.print()}
                  className="px-2.5 py-1 text-xs rounded bg-slate-900 text-white hover:bg-slate-800"
                >
                  Print / Save PDF
                </button>
                <button
                  onClick={() => setReportModal(null)}
                  className="p-1 rounded hover:bg-slate-100 text-slate-500"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>
            <div
              className="border border-slate-200 rounded p-3 bg-white"
              dangerouslySetInnerHTML={{ __html: reportModal.html_summary }}
            />
            {selected && selected.evidence_items.some((i: any) => (i.evidence_type || i.file_type) !== 'video_clip') && (
              <div className="space-y-2 pt-1">
                <div className="text-xs font-semibold text-slate-800 uppercase tracking-wide">
                  Captured Visual Evidence
                </div>
                <div className="grid grid-cols-2 gap-3">
                  {selected.evidence_items
                    .filter((item: any) => (item.evidence_type || item.file_type) !== 'video_clip')
                    .map((item: any) => {
                      const label = String(item.evidence_type || item.file_type || 'evidence');
                      return (
                        <div key={item.id} className="border border-slate-200 rounded p-2 bg-slate-50">
                          <div className="text-[10px] font-semibold text-slate-600 uppercase mb-1">
                            {label.replace(/_/g, ' ')}
                          </div>
                          <img
                            src={item.image_url}
                            alt={label}
                            className="w-full max-h-48 object-contain rounded bg-white"
                          />
                        </div>
                      );
                    })}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
