#!/bin/bash

function deploy_vision_rules() {
    oc new-project vision-rules

    oc apply -f deployment.yaml -n vision-rules
    oc apply -f service.yaml -n vision-rules
    oc apply -f route.yaml -n vision-rules

    oc get configmap -n openshift-config-managed default-ingress-cert \
        -o jsonpath='{.data.ca-bundle\.crt}' >ca-bundle.crt

    # Create ConfigMap
    oc create configmap ca-bundle \
        --from-file=ca-bundle.crt=ca-bundle.crt \
        -n vision-rules
}

for cluster in $(cat cluster_urls.txt); do
    echo "Switching to cluster: $cluster"
    oc login $cluster -u admin -p openshiftgitops --insecure-skip-tls-verify=true

    deploy_vision_rules
done
