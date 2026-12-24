import { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { Check, Download, ExternalLink, Eye, X, XCircle } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useGlobalFilters } from '../context/FilterContext';
import { apiClient } from '../services/api';
import type { ViolationDetail, ViolationRead } from '../types/traffic';

export function ViolationsPage() {
  const { hasRole } = useAuth();
  const canReview = hasRole('admin', 'reviewer');
  const { filters } = useGlobalFilters();
  const [searchParams] = useSearchParams();
  const [violations, setViolations] = useState<ViolationRead[]>([]);
  const [violationType, setViolationType] = useState(filters.violationCategory || '');
  const [reviewStatus, setReviewStatus] = useState(searchParams.get('review_status') || '');
  const [minConf, setMinConf] = useState('');
  const [selected, setSelected] = useState<ViolationDetail | null>(null);
  const detailRef = useRef<HTMLDivElement | null>(null);

  const loadViolations = useCallback(async () => {
    try {
      const res = await apiClient.getViolations({
        cameraId: filters.cameraId ? Number(filters.cameraId) : undefined,
        violationType: violationType || undefined,
        reviewStatus: reviewStatus || undefined,
        minConfidence: minConf ? Number(minConf) : undefined,
        limit: 100,
      });
      setViolations(res.items);
    } catch {
      // ignore
    }
  }, [filters.cameraId, violationType, reviewStatus, minConf]);

  const handleExportCsv = () => {
    const header = [
      'Violation Code',
      'Track ID',
      'Type',
      'Plate',
      'Frame',
      'Confidence',
      'Speed (km/h)',
      'Review Status',
      'Timestamp',
    ];
    const rows = violations.map((v) => [
      v.violation_code,
      v.track_id,
      v.violation_type,
      v.registration_number || 'UNREADABLE',
      v.frame_number,
      (v.confidence * 100).toFixed(1) + '%',
      v.estimated_speed_kmph !== null ? v.estimated_speed_kmph.toFixed(1) : '',
      v.review_status,
      v.event_timestamp,
    ]);
    const csv = [header, ...rows].map((r) => r.join(',')).join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'trafficmind_violations.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  useEffect(() => {
    loadViolations();
  }, [loadViolations]);

  const handleInspect = async (id: number) => {
    try {
      const detail = await apiClient.getViolationDetail(id);
      setSelected(detail);
      setTimeout(() => {
        detailRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 50);
    } catch {
      // ignore
    }
  };

  const handleReview = async (id: number, status: 'verified' | 'rejected') => {
    try {
      await apiClient.submitReviewAction(id, { new_status: status });
      await loadViolations();
      if (selected?.id === id) {
        const updated = await apiClient.getViolationDetail(id);
        setSelected(updated);
      }
    } catch {
      // ignore
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-slate-900">Violation Management</h1>
          <p className="text-xs text-slate-500">
            Inspect helmet and traffic violations with captured full-frame, vehicle, and head crops
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={violationType}
            onChange={(e) => setViolationType(e.target.value)}
            className="border border-slate-200 rounded px-2.5 py-1.5 text-xs bg-white text-slate-700"
          >
            <option value="">All Violation Types</option>
            <option value="no_helmet">No Helmet</option>
            <option value="passenger_no_helmet">Passenger No Helmet</option>
            <option value="triple_riding">Triple Riding</option>
            <option value="no_seatbelt">No Seatbelt</option>
            <option value="passenger_no_seatbelt">Passenger No Seatbelt</option>
            <option value="overspeeding">Overspeeding</option>
            <option value="red_light_jump">Red Light Jump</option>
            <option value="wrong_way">Wrong Way</option>
            <option value="sudden_lane_change">Sudden Lane Change</option>
            <option value="dangerous_weaving">Dangerous Weaving</option>
            <option value="unsafe_proximity">Unsafe Proximity</option>
            <option value="abrupt_acceleration">Abrupt Acceleration</option>
            <option value="abrupt_deceleration">Abrupt Deceleration</option>
            <option value="dangerous_turning">Dangerous Turning</option>
            <option value="watchlist_alert">Watchlist Alert</option>
          </select>
          <div className="inline-flex rounded border border-slate-200 bg-white p-0.5 text-xs">
            {[
              { label: 'All', value: '' },
              { label: 'Pending', value: 'pending' },
              { label: 'Verified', value: 'verified' },
              { label: 'Rejected', value: 'rejected' },
            ].map((pill) => (
              <button
                key={pill.label}
                type="button"
                onClick={() => setReviewStatus(pill.value)}
                className={`px-2.5 py-1 rounded font-medium transition-colors ${
                  reviewStatus === pill.value
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
                }`}
              >
                {pill.label}
              </button>
            ))}
          </div>
          <input
            type="number"
            step="0.05"
            min="0"
            max="1"
            placeholder="Min Conf (e.g. 0.5)"
            value={minConf}
            onChange={(e) => setMinConf(e.target.value)}
            className="border border-slate-200 rounded px-2.5 py-1.5 text-xs bg-white w-36 tabular-nums"
          />
          <button
            type="button"
            onClick={handleExportCsv}
            disabled={violations.length === 0}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Export CSV</span>
          </button>
        </div>
      </div>

      {!canReview && (
        <div className="bg-blue-50 border border-blue-200 text-blue-800 rounded-md px-3 py-2 text-xs">
          <strong>Read-Only Operations View</strong> — Candidate violations are escalated to an Enforcement Reviewer for verification or plate correction.
        </div>
      )}

      <div className="bg-white border border-slate-200 rounded-md p-4">
        <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide mb-3">
          Detected Violations ({violations.length})
        </h2>
        {violations.length === 0 ? (
          <div className="text-xs text-slate-500 py-8 text-center">
            No violations recorded yet. Process a motorcycle video in Live Monitoring.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 text-slate-500">
                <tr>
                  <th className="py-2 pr-3 font-medium">Violation ID</th>
                  <th className="py-2 pr-3 font-medium">Plate</th>
                  <th className="py-2 pr-3 font-medium">Type</th>
                  <th className="py-2 pr-3 font-medium">Frame</th>
                  <th className="py-2 pr-3 font-medium">Confidence</th>
                  <th className="py-2 pr-3 font-medium">Review Status</th>
                  <th className="py-2 text-right font-medium">Evidence</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {violations.map((v) => (
                  <tr key={v.id} className="hover:bg-slate-50">
                    <td className="py-2 pr-3 font-mono font-semibold text-slate-900">
                      {v.violation_code}
                    </td>
                    <td className="py-2 pr-3 font-mono text-xs">
                      {v.registration_number ? (
                        <span className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-800 border border-slate-200">
                          {v.registration_number}
                        </span>
                      ) : (
                        <span className="text-slate-400">Unreadable</span>
                      )}
                    </td>
                    <td className="py-2 pr-3">
                      <span
                        className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium capitalize border ${
                          ['no_helmet', 'passenger_no_helmet', 'triple_riding', 'red_light_jump', 'wrong_way', 'overspeeding'].includes(
                            v.violation_type
                          )
                            ? 'bg-red-50 text-red-700 border-red-200'
                            : 'bg-amber-50 text-amber-700 border-amber-200'
                        }`}
                      >
                        {v.violation_type.replace(/_/g, ' ')}
                      </span>
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-600">#{v.frame_number}</td>
                    <td className="py-2 pr-3 font-mono text-slate-600">
                      {(v.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 pr-3">
                      <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium bg-amber-50 text-amber-700 border border-amber-200 capitalize">
                        {v.review_status}
                      </span>
                    </td>
                    <td className="py-2 text-right space-x-1.5">
                      {canReview && (
                        <>
                          <button
                            onClick={() => handleReview(v.id, 'verified')}
                            className="inline-flex items-center gap-1 px-2 py-1 rounded border border-emerald-200 text-emerald-700 hover:bg-emerald-50"
                            title="Verify Violation"
                          >
                            <Check className="h-3 w-3" />
                            <span>Verify</span>
                          </button>
                          <button
                            onClick={() => handleReview(v.id, 'rejected')}
                            className="inline-flex items-center gap-1 px-2 py-1 rounded border border-red-200 text-red-600 hover:bg-red-50"
                            title="Reject Violation"
                          >
                            <XCircle className="h-3 w-3" />
                            <span>Reject</span>
                          </button>
                        </>
                      )}
                      <button
                        onClick={() => handleInspect(v.id)}
                        className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-200 text-slate-700 hover:bg-slate-100"
                      >
                        <Eye className="h-3 w-3" />
                        <span>Inspect</span>
                      </button>
                      {canReview && (
                        <Link
                          to={`/evidence?violation_id=${v.id}`}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-200 text-slate-700 hover:bg-slate-100"
                          title="Open in Forensic Evidence Center"
                        >
                          <ExternalLink className="h-3 w-3" />
                          <span>Workbench</span>
                        </Link>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {selected && (
        <div ref={detailRef} className="bg-white border border-slate-200 rounded-md p-4 space-y-3">
          <div className="flex items-center justify-between border-b border-slate-200 pb-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Evidence Viewer — {selected.violation_code} ({selected.track_code || 'Track'})
              </h3>
              <p className="text-[11px] text-slate-500 font-mono">
                Frame #{selected.frame_number} | Confidence {(selected.confidence * 100).toFixed(1)}%
                | Occupant: {selected.occupant?.role ?? 'rider'} ({selected.occupant?.helmet_status})
              </p>
            </div>
            <button
              onClick={() => setSelected(null)}
              className="p-1 rounded hover:bg-slate-100 text-slate-500"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            {selected.evidence_items.map((ev) => (
              <div key={ev.id} className="border border-slate-200 rounded p-2 bg-slate-50">
                <div className="text-[11px] font-medium text-slate-700 uppercase mb-1.5">
                  {ev.evidence_type.replace(/_/g, ' ')}
                </div>
                {ev.image_url ? (
                  ev.evidence_type === 'video_clip' ? (
                    <video
                      src={ev.image_url}
                      controls
                      className="w-full h-44 rounded bg-black border border-slate-200"
                    />
                  ) : (
                    <img
                      src={ev.image_url}
                      alt={ev.evidence_type}
                      className="w-full h-44 object-contain rounded bg-white border border-slate-200"
                    />
                  )
                ) : (
                  <div className="h-44 flex items-center justify-center text-xs text-slate-400">
                    Unavailable
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
