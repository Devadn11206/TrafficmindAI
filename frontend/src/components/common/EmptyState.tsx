import type { ReactNode } from 'react';
import { Inbox } from 'lucide-react';

interface EmptyStateProps {
  title: string;
  description: string;
  action?: ReactNode;
}

export function EmptyState({ title, description, action }: EmptyStateProps) {
  return (
    <div className="bg-white border border-slate-200 rounded-md p-8 text-center flex flex-col items-center justify-center gap-2">
      <div className="h-9 w-9 rounded-full bg-slate-100 text-slate-400 flex items-center justify-center">
        <Inbox className="h-4 w-4" />
      </div>
      <div className="text-xs font-semibold text-slate-800">{title}</div>
      <p className="text-xs text-slate-500 max-w-md">{description}</p>
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}
