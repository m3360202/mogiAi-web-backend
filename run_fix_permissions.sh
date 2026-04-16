#!/bin/bash

# 修复 Artifact Registry 权限 - 直接运行版本
# 项目 ID: mogi-476914

set -e

PROJECT_ID="mogi-476914"
SA_NAME="github-actions"
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
REPOSITORY="cloud-run-source-deploy"
LOCATION="asia-northeast1"

echo "🔧 修复 Artifact Registry 权限"
echo "=================================="
echo ""
echo "📋 配置信息："
echo "   Project ID: $PROJECT_ID"
echo "   服务账号: $SA_EMAIL"
echo "   仓库: $REPOSITORY"
echo "   区域: $LOCATION"
echo ""

# 检查服务账号是否存在
echo "🔍 检查服务账号..."
if ! gcloud iam service-accounts describe "$SA_EMAIL" --project="$PROJECT_ID" &>/dev/null; then
    echo "❌ 服务账号不存在: $SA_EMAIL"
    echo "   请先创建服务账号或检查项目 ID 是否正确"
    exit 1
else
    echo "✅ 服务账号存在"
fi

echo ""
echo "🔐 授予必要的权限..."
echo ""

# 1. Cloud Run 管理员权限
echo "   1. 授予 roles/run.admin..."
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="roles/run.admin" \
    --quiet && echo "      ✅ 完成" || echo "      ⚠️  权限可能已存在"

# 2. Artifact Registry Writer 权限（项目级别）
echo "   2. 授予 roles/artifactregistry.writer (项目级别)..."
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="roles/artifactregistry.writer" \
    --quiet && echo "      ✅ 完成" || echo "      ⚠️  权限可能已存在"

# 3. Artifact Registry Writer 权限（仓库级别 - 关键！）
echo "   3. 授予 roles/artifactregistry.writer (仓库级别) - 这是关键步骤..."
if gcloud artifacts repositories describe "$REPOSITORY" \
    --location=$LOCATION \
    --project="$PROJECT_ID" &>/dev/null; then
    gcloud artifacts repositories add-iam-policy-binding "$REPOSITORY" \
        --location="$LOCATION" \
        --member="serviceAccount:${SA_EMAIL}" \
        --role="roles/artifactregistry.writer" \
        --project="$PROJECT_ID" \
        --quiet && echo "      ✅ 完成" || echo "      ⚠️  权限可能已存在"
else
    echo "      ⚠️  仓库 $REPOSITORY 不存在，跳过仓库级别权限"
    echo "      提示: 如果需要，可以运行以下命令创建仓库："
    echo "      gcloud artifacts repositories create $REPOSITORY \\"
    echo "          --repository-format=docker \\"
    echo "          --location=$LOCATION \\"
    echo "          --project=$PROJECT_ID"
fi

# 4. Service Account User 权限
echo "   4. 授予 roles/iam.serviceAccountUser..."
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="roles/iam.serviceAccountUser" \
    --quiet && echo "      ✅ 完成" || echo "      ⚠️  权限可能已存在"

# 5. Cloud Build Editor 权限
echo "   5. 授予 roles/cloudbuild.builds.editor..."
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="roles/cloudbuild.builds.editor" \
    --quiet && echo "      ✅ 完成" || echo "      ⚠️  权限可能已存在"

echo ""
echo "✅ 权限授予完成！"
echo ""

# 验证权限
echo "🔍 验证权限..."
echo ""
echo "项目级别权限："
gcloud projects get-iam-policy "$PROJECT_ID" \
    --flatten="bindings[].members" \
    --filter="bindings.members:serviceAccount:${SA_EMAIL}" \
    --format="table(bindings.role)" 2>/dev/null || echo "   无法获取权限列表"

if gcloud artifacts repositories describe "$REPOSITORY" \
    --location=$LOCATION \
    --project="$PROJECT_ID" &>/dev/null; then
    echo ""
    echo "仓库级别权限："
    gcloud artifacts repositories get-iam-policy "$REPOSITORY" \
        --location=$LOCATION \
        --project="$PROJECT_ID" \
        --format="table(bindings.members,bindings.role)" 2>/dev/null || echo "   无法获取权限列表"
fi

echo ""
echo "✨ 完成！现在可以重新运行 GitHub Actions 工作流了。"
echo ""
echo "📝 提示: 如果权限仍然不生效，请等待几分钟让权限传播，然后重试。"
