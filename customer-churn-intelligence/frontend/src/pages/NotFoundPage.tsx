import { Link } from "react-router-dom";
import { PageContainer } from "@/components/common/PageContainer";

export function NotFoundPage() {
  return (
    <PageContainer>
      <div className="rounded-lg border border-border bg-surface p-8 text-center">
        <p className="text-xs font-semibold uppercase tracking-wider text-muted">404</p>
        <h1 className="mt-2 text-xl font-semibold text-ink">Page Not Found</h1>
        <p className="mt-1 text-sm text-muted">
          The requested route does not exist in Churn Intelligence.
        </p>
        <Link
          to="/"
          className="mt-5 inline-flex items-center rounded-md bg-accent px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
        >
          Return to Dashboard
        </Link>
      </div>
    </PageContainer>
  );
}
