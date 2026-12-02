import { createBrowserRouter } from "react-router-dom";
import { AppLayout } from "@/components/layout/AppLayout";
import { ChurnInsightsPage } from "@/pages/ChurnInsightsPage";
import { DashboardPage } from "@/pages/DashboardPage";
import { DataOverviewPage } from "@/pages/DataOverviewPage";
import { EDAPage } from "@/pages/EDAPage";
import { ExplainabilityPage } from "@/pages/ExplainabilityPage";
import { ModelComparisonPage } from "@/pages/ModelComparisonPage";
import { NotFoundPage } from "@/pages/NotFoundPage";
import { PredictionsPage } from "@/pages/PredictionsPage";
import { RetentionPage } from "@/pages/RetentionPage";
import { RiskStratificationPage } from "@/pages/RiskStratificationPage";

export const router = createBrowserRouter([
  {
    element: <AppLayout />,
    children: [
      { path: "/", element: <DashboardPage /> },
      { path: "/data-overview", element: <DataOverviewPage /> },
      { path: "/eda", element: <EDAPage /> },
      { path: "/models", element: <ModelComparisonPage /> },
      { path: "/predictions", element: <PredictionsPage /> },
      { path: "/insights", element: <ChurnInsightsPage /> },
      { path: "/explainability", element: <ExplainabilityPage /> },
      { path: "/risk", element: <RiskStratificationPage /> },
      { path: "/retention", element: <RetentionPage /> },
      { path: "*", element: <NotFoundPage /> },
    ],
  },
]);
