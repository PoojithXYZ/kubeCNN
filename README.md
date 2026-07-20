# my laptop

minikube start
kubectl get hpa mnist-api --watch
minikube service mnist-ui-service

# after cloning repo

minikube start --driver=docker --cpus=2 --memory=2560mb
minikube addons enable metrics-server

eval $(minikube docker-env)
\# Windows : minikube docker-env | Invoke-Expression

docker build -t mnist-api:latest -f Dockerfile.api .
docker build -t mnist-ui:latest -f Dockerfile.ui .
kubectl apply -f kubernetes-manifests.yaml
kubectl autoscale deployment mnist-api --cpu=50% --min=1 --max=5
minikube service mnist-ui-service

[in new terminal] kubectl get hpa mnist-api --watch

# images [to test in ui]
/images
